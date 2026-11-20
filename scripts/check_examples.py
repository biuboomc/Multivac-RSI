#!/usr/bin/env python3
"""Run ``launch_example.py --check-only`` on every example run configuration.

The compatibility sweep of loop-defined layers (step 7): every
``examples/run_configs/*.json`` must still load, bind and pass the controller's
``--check-plugins`` pre-check at HEAD. A check-only launch starts nothing and
leaves no run behind (launch_example checks in a staging directory beside the
records), so this is safe to run on the control host at any time; it needs the
site profile launch_example reads.

    python3 scripts/check_examples.py [--patch FRAGMENT ...] [--only NAME ...]

Prints one JSON line per example and a summary; exits 1 if any failed.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def example_names(root: Path = ROOT) -> list[str]:
    return sorted(path.stem for path in (root / "examples/run_configs").glob("*.json"))


def command(name: str, run_id: str, patches=()) -> list[str]:
    argv = [sys.executable, str(ROOT / "scripts/launch_example.py")]
    for patch in patches:
        argv += ["--patch", patch]
    return argv + [name, run_id, "--check-only"]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--patch", action="append", default=[])
    parser.add_argument("--only", action="append", default=[])
    parser.add_argument("--prefix", default="sweep-check-" + time.strftime("%Y%m%d%H%M%S"))
    args = parser.parse_args(argv)
    names = args.only or example_names()
    failed, unchecked = [], {}
    for name in names:
        done = subprocess.run(command(name, f"{args.prefix}-{name}"[:120], args.patch),
                              capture_output=True, text=True, cwd=ROOT)
        lines = [line for line in done.stdout.splitlines() if line.startswith("{")]
        try:
            summary = json.loads(lines[-1]) if lines else {}
        except ValueError:
            summary = {}
        ok = done.returncode == 0 and summary.get("check_ok") is True
        row = {"example": name, "ok": ok, "returncode": done.returncode}
        # An all-green sweep used to prove exactly one thing: every check
        # subprocess exited 0. Which items actually looked at something was in the
        # controller's report and read by nobody, so print it per example and
        # collect, per item, the examples where it proved nothing.
        items = summary.get("check_items") or {}
        if items:
            row["items"] = items
            for item, status in items.items():
                if status != "checked":
                    unchecked.setdefault(item, {}).setdefault(status, []).append(name)
        if summary.get("check_warnings"):
            # A passing check may still warn (``launch_readiness.warnings``).
            row["warnings"] = summary["check_warnings"]
        if summary.get("check_notes"):
            # Said, not refused: ignored agent env, the observation digest.
            row["notes"] = summary["check_notes"]
        if not ok:
            row["tail"] = (summary.get("check_tail")
                           or [line for line in (done.stderr or done.stdout).splitlines() if line.strip()][-5:])
            failed.append(name)
        print(json.dumps(row), flush=True)
    print(json.dumps({"examples": len(names), "failed": failed, "items_not_checked": unchecked}))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
