"""Attempt-score and token-score curves of a run or a layer stack, from its own records.

The table comes from ``multivac_rsi.monitoring.curves`` (the Monitor draws the same
data as a step chart). Works on a run that is still going.

Usage: python scripts/attempt_curves.py RUN_DIR [--csv OUT.csv] [--plot OUT.png] [--target 0.6]
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys

SOURCE = Path(__file__).resolve().parents[1] / "src"
if (SOURCE / "multivac_rsi/monitoring/curves.py").is_file():
    sys.path.insert(0, str(SOURCE))  # the script's own checkout or run snapshot, not another installed copy
from multivac_rsi.monitoring.curves import COLUMNS, curves  # noqa: E402


def plot(rows: list[dict], path: Path, *, title: str, target: float | None) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    candidates = [r for r in rows if r["kind"] == "candidate"]
    reference = next((r["score"] for r in rows if r["kind"] == "reference"), None)
    figure, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for axis, key, label in ((axes[0], "index", "evaluation attempt"),
                             (axes[1], "stack_tokens", "tokens used before submission (millions)")):
        scale = 1e6 if key == "stack_tokens" else 1
        xs = [r[key] / scale for r in candidates]
        ys = [r["score"] for r in candidates]
        axis.plot(xs, ys, marker="o", linewidth=1)
        best, running = None, []
        for y in ys:
            best = y if best is None else max(best, y)
            running.append(best)
        axis.step(xs, running, where="post", linestyle="--", linewidth=1, label="best so far")
        for r in candidates:
            if r["selected"]:
                axis.plot(r[key] / scale, r["score"], marker="*", markersize=14, linestyle="none", label="selected")
        if reference is not None:
            axis.axhline(reference, color="gray", linewidth=1, label="reference")
        if target is not None:
            axis.axhline(target, color="red", linewidth=1, linestyle=":", label="target")
        axis.set_xlabel(label)
        axis.set_ylabel("score")
        axis.legend(fontsize=8)
    figure.suptitle(title)
    figure.savefig(path, dpi=120)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--csv", type=Path, help="write the table here instead of stdout")
    parser.add_argument("--plot", type=Path, help="also draw both curves to this image (needs matplotlib)")
    parser.add_argument("--target", type=float, help="draw this score as the target line")
    args = parser.parse_args(argv)
    try:
        rows = curves(args.run_dir)
    except ValueError as error:
        raise SystemExit(str(error)) from None
    stream = open(args.csv, "w", newline="", encoding="utf-8") if args.csv else sys.stdout
    writer = csv.DictWriter(stream, fieldnames=COLUMNS)
    writer.writeheader()
    writer.writerows(rows)
    if args.csv:
        stream.close()
    if args.plot:
        plot(rows, args.plot, title=args.run_dir.name, target=args.target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
