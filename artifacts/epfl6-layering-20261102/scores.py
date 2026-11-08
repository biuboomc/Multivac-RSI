"""Every mean_lut_ratio in a run, with the split and candidate it belongs to.

Gate and sealed get reported separately, never whichever is better, and a gate
number is only comparable to the gate baseline (1.5773059818086757 on five
validation instances), not the sealed one (1.925573).
"""
import json, sys
from pathlib import Path

run = Path(sys.argv[1])
rows = []
for receipt in sorted(run.rglob("receipt.json")):
    try:
        d = json.loads(receipt.read_text())
    except Exception:
        continue
    m = (d.get("metrics") or {}).get("mean_lut_ratio")
    if m is None:
        continue
    md = d.get("metadata") or {}
    rows.append((receipt.parent.name, md.get("split"), md.get("instances"), m,
                 (d.get("metrics") or {}).get("feasible_rate")))
if not rows:
    print("  no mean_lut_ratio anywhere in this run yet")
for name, split, inst, m, feas in rows:
    print(f"  {name:46s} split={str(split):11s} n={inst} "
          f"mean_lut_ratio={m!r} feasible_rate={feas}")
