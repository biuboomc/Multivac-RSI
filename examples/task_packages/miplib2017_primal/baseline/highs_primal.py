"""Baseline MIP primal heuristic: HiGHS with default settings under the time limit.

Usage: python3 highs_primal.py <model.mps.gz> <solution.sol> <time_limit_s> <threads>
Writes the incumbent in MIPLIB .sol format when HiGHS finds one; otherwise no file.
"""
import gzip
import shutil
import sys
import tempfile

import highspy


def read_model(highs, model):
    """Load ``model`` into ``highs``, unpacking a gzipped one ourselves.

    HiGHS reads gzip only when it was built against zlib, and a build without
    it cannot read the instances at all.
    """
    if not model.endswith(".gz"):
        return highs.readModel(model)
    with tempfile.NamedTemporaryFile(suffix=".mps") as plain:
        with gzip.open(model, "rb") as packed:
            shutil.copyfileobj(packed, plain)
        plain.flush()
        return highs.readModel(plain.name)


def main(argv):
    if len(argv) != 5:
        raise SystemExit("usage: highs_primal.py <model.mps.gz> <solution.sol> <time_limit_s> <threads>")
    model, output, limit, threads = argv[1], argv[2], float(argv[3]), int(argv[4])
    highs = highspy.Highs()
    highs.setOptionValue("output_flag", False)
    # Leave a margin for reading the model and writing the solution.
    highs.setOptionValue("time_limit", max(1.0, 0.9 * limit - 5.0))
    highs.setOptionValue("threads", threads)
    highs.setOptionValue("mip_rel_gap", 0.0)
    if read_model(highs, model) != highspy.HighsStatus.kOk:
        raise SystemExit("HiGHS could not read " + model)
    highs.run()
    info = highs.getInfo()
    if info.primal_solution_status != 2:  # 2 = feasible
        print("no feasible solution; model status", highs.modelStatusToString(highs.getModelStatus()), file=sys.stderr)
        return
    values = highs.getSolution().col_value
    names = highs.getLp().col_names_
    with open(output, "w", encoding="utf-8") as handle:
        handle.write("=obj= %.17g\n" % info.objective_function_value)
        for name, value in zip(names, values):
            if value != 0.0:
                handle.write("%s %.17g\n" % (name, value))


if __name__ == "__main__":
    main(sys.argv)
