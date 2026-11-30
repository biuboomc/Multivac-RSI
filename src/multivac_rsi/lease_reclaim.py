"""Account for the compute leases a killed controller left held, and release them where a backend can.

Audit 2026-11-23, item 2.18: a controller killed hard (``kill -9``, out of
memory) never runs its release path, so the units it leased stay up until the
backend's own placeholder lifetime ends (the session's wall + 600 s), holding
cards. Its leases are on disk -- one record per held lease under
``control/compute_leases/open`` (:mod:`multivac_rsi.compute.held_leases`) -- but
nothing read them: :func:`multivac_rsi.run_takeover.reclaim_open_leases` had no
caller.

``multivac-rsi-reclaim-leases RUN_DIR`` lists them, with what an operator needs
to stop each by hand. ``--release`` hands them to the run's own backend (built
from ``control/run_config.json``) and prints each outcome. It touches only the
records in that run directory, and only those that name that run; it refuses
while the run's controller still owns the directory; and it reports a release
only where the backend confirms the unit is gone. A backend that cannot stop a
unit another process started -- remote scheduler backends
included -- releases nothing, and each lease is printed as not released, with
its handle, rather than claimed.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from multivac_rsi.compute.held_leases import HELD_DIR, HeldLeases, held_dir

#: Facts of a record that are printed (never its image, fingerprints or anything a plugin added).
_SHOWN = ("lease_id", "backend", "handle", "namespace", "state", "role", "gpu", "cpu", "mem_gb", "label", "run_id")


def _run_id(run_dir: Path) -> str | None:
    try:
        value = json.loads((run_dir / "task_spec.json").read_text(encoding="utf-8")).get("run_id")
    except (OSError, ValueError, AttributeError):
        return None
    return value if isinstance(value, str) and value else None


def held_report(run_dir) -> dict:
    """What this run directory says it holds, and whether its controller still owns it."""
    from multivac_rsi.run_takeover import owner_verdict
    run_dir = Path(run_dir)
    run_id = _run_id(run_dir)
    verdict = owner_verdict(run_dir)
    now = time.time()
    leases = []
    for entry in HeldLeases(held_dir(run_dir)).entries():
        shown = {key: entry.get(key) for key in _SHOWN}
        recorded = entry.get("recorded_at_wall")
        shown["recorded_age_s"] = (round(now - recorded, 1)
                                   if type(recorded) in (int, float) else None)
        shown["this_run"] = run_id is not None and entry.get("run_id") == run_id
        leases.append(shown)
    return {"run_dir": str(run_dir), "run_id": run_id, "owned": bool(verdict.get("owned")),
            "owner_reason": verdict.get("reason"), "held_dir": HELD_DIR, "leases": leases}


def _run_backend(run_dir: Path):
    """The run's own compute backend, from the configuration it started with."""
    from multivac_rsi.compute.resolver import ComputeBackendResolver
    config = json.loads((run_dir / "control" / "run_config.json").read_text(encoding="utf-8"))
    if isinstance(config, dict) and "runtime" in config and "compute" in config:
        raise ValueError("control/run_config.json cannot specify both 'runtime' and 'compute'")
    compute = (config.get("runtime") if "runtime" in config else config.get("compute")) if isinstance(config, dict) else None
    if not isinstance(compute, dict):
        raise ValueError("control/run_config.json names no runtime/compute backend")
    return ComputeBackendResolver().create({"backend": compute.get("backend"),
                                            "options": compute.get("options") or {}})


def release(run_dir, backend=None) -> dict:
    """Release what can be released; every lease ends ``released`` or ``not_released`` with a reason."""
    from multivac_rsi.run_takeover import reclaim_open_leases_detailed
    report = held_report(run_dir)
    run_dir = Path(run_dir)

    def refused(reason):
        return {**report, "released": [], "not_released": [
            {"lease_id": lease["lease_id"], "reason": reason, "handle": lease["handle"]}
            for lease in report["leases"]]}
    if not report["leases"]:
        return {**report, "released": [], "not_released": []}
    if report["owned"]:
        return refused("the run's controller still owns the directory")
    if report["run_id"] is None:
        return refused("task_spec.json names no run, so no record can be shown to belong to it")
    if backend is None:
        try:
            backend = _run_backend(run_dir)
        except Exception as error:  # noqa: BLE001 - said per lease, never raised past the operator
            return refused("the run's backend could not be built: %s" % type(error).__name__)
    outcome = reclaim_open_leases_detailed(run_dir, backend, run_id=report["run_id"])
    handles = {lease["lease_id"]: lease["handle"] for lease in report["leases"]}
    not_released = [{**item, "handle": item.get("handle", handles.get(item["lease_id"]))}
                    for item in outcome["needs_inspection"]]
    return {**report, "released": [str(lid) for lid in outcome["reclaimed"]], "not_released": not_released}


def _lines(result: dict, released: bool) -> list[str]:
    lines = ["run %s: %d held lease(s) recorded under %s; controller %s (%s)" % (
        result["run_id"] or "?", len(result["leases"]), result["held_dir"],
        "still owns it" if result["owned"] else "does not own it", result["owner_reason"])]
    gone = set(result.get("released", ()))
    why = {item["lease_id"]: item["reason"] for item in result.get("not_released", ())}
    for lease in result["leases"]:
        facts = " ".join("%s=%s" % (key, lease[key]) for key in
                         ("backend", "handle", "namespace", "role", "gpu", "state", "recorded_age_s")
                         if lease.get(key) is not None)
        if not released:
            verdict = "listed" + ("" if lease["this_run"] else " (names another run)")
        elif lease["lease_id"] in gone:
            verdict = "released"
        else:
            verdict = "NOT released: " + why.get(lease["lease_id"], "unknown")
        lines.append("  lease %s  %s  -> %s" % (lease["lease_id"], facts, verdict))
    return lines


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="multivac-rsi-reclaim-leases",
        description="List the compute leases a run directory says it still holds; "
                    "with --release, ask that run's backend to release them.")
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--release", action="store_true",
                        help="release them (default: only list); refused while the run's controller owns it")
    parser.add_argument("--json", action="store_true", help="print the result as JSON")
    args = parser.parse_args(argv)
    if not args.run_dir.is_dir():
        parser.error("not a directory: %s" % args.run_dir)
    result = release(args.run_dir) if args.release else held_report(args.run_dir)
    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        print("\n".join(_lines(result, args.release)))
    return 1 if args.release and result.get("not_released") else 0


if __name__ == "__main__":
    sys.exit(main())
