"""Baseline wind farm layout: spread the turbines as far apart as the site allows.

Usage: python3 spread.py <instance_dir> <layout.json> <time_limit_s>

Candidate points on a fine grid inside the site polygons are chosen by
farthest-point sampling, so turbines start at the site extremes and fill
inwards. Wind data is not used.
"""
import json
import sys

import numpy as np


def inside(points, polygon):
    """Even-odd rule for each point against one polygon."""
    x, y = points[:, 0], points[:, 1]
    result = np.zeros(len(points), dtype=bool)
    vertices = np.asarray(polygon, dtype=float)
    for (x1, y1), (x2, y2) in zip(vertices, np.roll(vertices, -1, axis=0)):
        crosses = (y1 > y) != (y2 > y)
        with np.errstate(divide="ignore", invalid="ignore"):
            at = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
        result ^= crosses & (x < at)
    return result


def main(argv):
    if len(argv) != 4:
        raise SystemExit("usage: spread.py <instance_dir> <layout.json> <time_limit_s>")
    with open(argv[1].rstrip("/") + "/spec.json", encoding="utf-8") as handle:
        spec = json.load(handle)
    polygons = [np.asarray(p, dtype=float) for p in spec["boundaries"]]
    corners = np.vstack(polygons)
    step = spec["min_spacing_m"] / 8.0
    xs = np.arange(corners[:, 0].min(), corners[:, 0].max() + step, step)
    ys = np.arange(corners[:, 1].min(), corners[:, 1].max() + step, step)
    grid = np.array([(x, y) for x in xs for y in ys])
    candidates = grid[np.any([inside(grid, polygon) for polygon in polygons], axis=0)]
    chosen = [int(np.argmax(np.linalg.norm(candidates - candidates.mean(axis=0), axis=1)))]
    nearest = np.linalg.norm(candidates - candidates[chosen[0]], axis=1)
    while len(chosen) < spec["n_turbines"]:
        pick = int(np.argmax(nearest))
        chosen.append(pick)
        nearest = np.minimum(nearest, np.linalg.norm(candidates - candidates[pick], axis=1))
    layout = candidates[chosen]
    with open(argv[2], "w", encoding="utf-8") as handle:
        json.dump({"x": layout[:, 0].tolist(), "y": layout[:, 1].tolist()}, handle)


if __name__ == "__main__":
    main(sys.argv)
