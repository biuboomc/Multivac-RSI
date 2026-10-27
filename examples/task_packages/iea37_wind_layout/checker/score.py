"""Score one IEA37 case study 3/4 layout with the official AEP calculator.

Usage: python3 score.py <instance_dir> <layout.json>
Prints one JSON line {"feasible": bool, "objective": AEP in MWh|null, ...}.
A layout is feasible with exactly ``n_turbines`` finite positions, each inside
one of the site polygons (within ``boundary_tolerance_m``) and every pair at
least ``min_spacing_m`` apart. The AEP is the sum over wind directions of the
official ``calcAEPcs3`` from ``iea37-aepcalc.py`` (higher is better).
"""
import importlib.util
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def official():
    spec = importlib.util.spec_from_file_location("iea37_aepcalc", os.path.join(HERE, "iea37-aepcalc.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def segment_distance(point, a, b):
    ab, ap = b - a, point - a
    t = 0.0 if not ab.any() else min(1.0, max(0.0, float(np.dot(ap, ab) / np.dot(ab, ab))))
    return float(np.linalg.norm(point - (a + t * ab)))


def inside(point, polygon, tolerance):
    x, y = point
    hit = False
    for a, b in zip(polygon, np.roll(polygon, -1, axis=0)):
        if segment_distance(point, a, b) <= tolerance:
            return True
        if (a[1] > y) != (b[1] > y) and x < a[0] + (y - a[1]) * (b[0] - a[0]) / (b[1] - a[1]):
            hit = not hit
    return hit


def score(instance_dir, layout_path):
    with open(os.path.join(instance_dir, "spec.json"), encoding="utf-8") as handle:
        spec = json.load(handle)
    try:
        with open(layout_path, encoding="utf-8") as handle:
            layout = json.load(handle)
        x, y = layout["x"], layout["y"]
        coords = np.column_stack([np.asarray(x, dtype=float), np.asarray(y, dtype=float)])
    except (OSError, ValueError, KeyError, TypeError) as error:
        return {"feasible": False, "objective": None, "reason": "layout: " + str(error)[:200]}
    if coords.shape != (spec["n_turbines"], 2) or not np.isfinite(coords).all():
        return {"feasible": False, "objective": None, "reason": "turbine_count_or_values"}
    polygons = [np.asarray(p, dtype=float) for p in spec["boundaries"]]
    outside = [i for i, point in enumerate(coords)
               if not any(inside(point, polygon, spec["boundary_tolerance_m"]) for polygon in polygons)]
    if outside:
        return {"feasible": False, "objective": None, "reason": "outside_boundary", "turbines": outside[:10]}
    gaps = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=2)
    np.fill_diagonal(gaps, math.inf)
    if gaps.min() < spec["min_spacing_m"] - 1e-6:
        return {"feasible": False, "objective": None, "reason": "spacing", "min_gap_m": float(gaps.min())}
    calc = official()
    wind_dir, wind_freq, speeds, speed_probs, _, _, _ = calc.getWindRoseYAML(os.path.join(instance_dir, "windrose.yaml"))
    cut_in, cut_out, rated_ws, rated_power, diameter = calc.getTurbAtrbtYAML(os.path.join(instance_dir, "turbine.yaml"))
    aep = calc.calcAEPcs3(coords, wind_freq, speeds, speed_probs, wind_dir, diameter, cut_in, cut_out, rated_ws,
                          rated_power)
    return {"feasible": True, "objective": float(np.sum(aep)), "min_gap_m": float(gaps.min())}


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: score.py <instance_dir> <layout.json>")
    print(json.dumps(score(sys.argv[1], sys.argv[2])))
