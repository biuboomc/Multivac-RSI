"""The ``prior-only`` reference: answer without opening a single spectrum.

It submits one pKa, the median of the instance's buffer pH values. That is the
best a solver can do knowing only that the transition lies somewhere inside the
measured pH range, so the gap between this reference and any other solver is
what that solver got out of the images. It is a floor, not a method.

Usage: prior.py <instance_dir> <answer.json> <time_limit_s>
"""
import json
import statistics
import sys


def main(instance_dir, answer_path, _time_limit_s):
    with open(instance_dir + "/instance.json", encoding="utf-8") as stream:
        instance = json.load(stream)
    median = statistics.median(float(row["pH"]) for row in instance["buffers"])
    with open(answer_path, "w", encoding="utf-8") as stream:
        json.dump({"pka": [round(median, 3)], "reasoning": "prior-only: median buffer pH, no spectrum read"},
                  stream)


if __name__ == "__main__":
    main(*sys.argv[1:4])
