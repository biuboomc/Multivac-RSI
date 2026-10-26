"""Attempt-score and token-score curves of a run or a layer stack, from its own records.

Reads the base run's evaluation submissions (``gate_audit.jsonl``), completed
scores (``monitor_trajectory.jsonl``) and every run's ``ledger.jsonl`` under the
given directory, so a layer stack's upper-layer tokens count as well. Works on
a run that is still going.

Usage: python scripts/attempt_curves.py RUN_DIR [--csv OUT.csv] [--plot OUT.png] [--target 0.6]
"""
from __future__ import annotations

import argparse
import bisect
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys

SUBMIT_OPS = {"train.evaluate", "eval.submit"}
# Large folders that never hold a run of the stack.
SKIP = {"workspace", "agent_stage", "heval", "harness", "transfer_temp", "artifacts", "control"}
COLUMNS = ("index", "attempt_id", "kind", "submitted_at", "completed_at", "hours", "score", "selected",
           "base_tokens", "stack_tokens", "stack_gpu_s")


def _ts(value) -> float:
    if isinstance(value, (int, float)):
        return float(value)
    return datetime.fromisoformat(str(value).replace("Z", "+00:00")).timestamp()


def _iso(moment: float) -> str:
    return datetime.fromtimestamp(moment, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _jsonl(path: Path):
    try:
        with open(path, encoding="utf-8") as stream:
            for line in stream:
                try:
                    yield json.loads(line)
                except ValueError:
                    continue
    except OSError:
        return


def runs_under(root: Path) -> list[Path]:
    """Every run directory (one with a ledger) under ``root``; unreadable folders are skipped."""
    found = []
    for folder, dirs, files in os.walk(root, onerror=lambda error: None):
        if "ledger.jsonl" in files:
            found.append(Path(folder))
        dirs[:] = [name for name in dirs if name not in SKIP]
    return found


def _usage(run: Path):
    """Times of a run's charged ledger entries with cumulative tokens and GPU seconds."""
    rows = sorted((_ts(e["ts"]), int(e.get("tokens") or 0), float(e.get("gpu_s") or 0))
                  for e in _jsonl(run / "ledger.jsonl") if e.get("charged") and "ts" in e)
    times, tokens, gpu, total_tokens, total_gpu = [], [], [], 0, 0.0
    for moment, used, gpu_s in rows:
        total_tokens += used
        total_gpu += gpu_s
        times.append(moment)
        tokens.append(total_tokens)
        gpu.append(total_gpu)
    return times, tokens, gpu


def _at(usage, moment: float) -> tuple[int, float]:
    times, tokens, gpu = usage
    i = bisect.bisect_right(times, moment)
    return (tokens[i - 1], gpu[i - 1]) if i else (0, 0.0)


def curves(root: Path) -> list[dict]:
    runs = runs_under(root)
    bases = [run for run in runs if any(e.get("event") in {"submit", "reference_completed"}
                                        for e in _jsonl(run / "monitor_trajectory.jsonl"))]
    if len(bases) != 1:
        raise SystemExit(f"expected one base run with evaluations under {root}, found {len(bases)}")
    base = bases[0]
    usage = {run: _usage(run) for run in runs}
    start = min((u[0][0] for u in usage.values() if u[0]), default=None)
    try:
        state = json.loads((base / "heval/broker_state.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        state = {}
    primary = (state.get("last_result") or {}).get("primary_metric")
    submitted = {e["attempt_id"]: _ts(e["ts"]) for e in _jsonl(base / "gate_audit.jsonl")
                 if e.get("op") in SUBMIT_OPS and e.get("ok") and e.get("attempt_id")}
    points, seen = [], set()
    for event in _jsonl(base / "monitor_trajectory.jsonl"):
        aid = event.get("attempt_id")
        if aid in seen or not event.get("ok"):
            continue
        if event.get("event") == "reference_completed":
            metrics = event.get("metrics") or {}
            score = metrics.get(primary) if primary else (next(iter(metrics.values())) if len(metrics) == 1 else None)
            # The reference measures the starting model: no research went into it.
            kind, at = "reference", start
        elif event.get("event") == "submit" and event.get("aggregate") is not None:
            score, kind, at = event["aggregate"], "candidate", submitted.get(aid)
        else:
            continue
        if score is None:
            continue
        seen.add(aid)
        done = _ts(event["ts"])
        at = done if at is None else at
        points.append({"attempt_id": aid, "kind": kind, "submitted": at, "completed": done, "score": score})
    points.sort(key=lambda p: (p["kind"] != "reference", p["submitted"]))
    rows, index = [], 0
    for point in points:
        index += point["kind"] == "candidate"
        stack = [_at(u, point["submitted"]) for u in usage.values()]
        rows.append({"index": index if point["kind"] == "candidate" else 0, "attempt_id": point["attempt_id"],
                     "kind": point["kind"], "submitted_at": _iso(point["submitted"]),
                     "completed_at": _iso(point["completed"]),
                     "hours": round((point["submitted"] - start) / 3600, 3) if start else None,
                     "score": point["score"], "selected": point["attempt_id"] == state.get("selected_attempt_id"),
                     "base_tokens": _at(usage[base], point["submitted"])[0],
                     "stack_tokens": sum(tokens for tokens, _ in stack),
                     "stack_gpu_s": round(sum(gpu for _, gpu in stack), 1)})
    return rows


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
    rows = curves(args.run_dir)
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
