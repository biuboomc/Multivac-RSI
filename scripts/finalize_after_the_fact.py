#!/usr/bin/env python3
"""Perform, for one finished run, the finalize it configured and never got.

The three bounds are required and have no defaults. A post-hoc finalize is a
new charge made by an operator after the fact, not a continuation of the run's
own budget, so what it may spend is what somebody types here and nothing else.
``--dry-run`` admits the run, says what would be written and what the ending
reconstructs to, and spends nothing.

A run with lower runs is a layer stack, and the lower runs are where the
attempts are: the stack path finalizes those and reports the upper layer's own
refusal rather than guessing what the stack should now conclude.
``--this-run-only`` forces the single-run path, which for an upper layer will
refuse by name.

    python3 scripts/finalize_after_the_fact.py --run <run_dir> \
        --budget-evaluations 2 --budget-wall-s 3600 --budget-card-hours 0 [--dry-run]

Exit status: 0 performed (or admitted, under ``--dry-run``), 2 refused by name,
1 anything else.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REFUSED = 2


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="finalize_after_the_fact",
        description="finalize a finished run that never got its final measurement")
    ap.add_argument("--run", required=True, metavar="DIR",
                    help="the run directory to finalize (read, never rewritten)")
    # Required, and not because argparse is strict: the module refuses a budget
    # it was not given, and this keeps the two refusals the same one.
    ap.add_argument("--budget-evaluations", type=int, metavar="N",
                    help="evaluations this finalize may bill (no default)")
    ap.add_argument("--budget-wall-s", type=float, metavar="S",
                    help="wall seconds it may hold its lease for (no default)")
    ap.add_argument("--budget-card-hours", type=float, metavar="H",
                    help="must be 0: a post-hoc finalize is held to 0 cards per lease, "
                         "which the gateway enforces; a positive number is refused (no default)")
    ap.add_argument("--stamp", metavar="NAME", default=None,
                    help="name the overlay directory instead of taking the time")
    ap.add_argument("--this-run-only", action="store_true",
                    help="do not descend into lower runs, even on a layered run")
    ap.add_argument("--dry-run", action="store_true",
                    help="admit and report; write nothing and spend nothing")
    ap.add_argument("--json", action="store_true", help="print the record as JSON")
    return ap


def main(argv=None) -> int:
    from multivac_rsi import post_hoc_finalize as post_hoc

    options = parser().parse_args(argv)
    run = Path(options.run).expanduser()
    try:
        budget = post_hoc.PostHocBudget.authorized(
            evaluations=options.budget_evaluations,
            wall_s=options.budget_wall_s,
            card_hours=options.budget_card_hours)
        children = post_hoc.children_of(run)
        stack = bool(children) and not options.this_run_only
        performer = (post_hoc.finalize_stack_after_the_fact if stack
                     else post_hoc.finalize_after_the_fact)
        print("%s: %s%s" % ("would finalize" if options.dry_run else "finalizing", run,
                            (" (%d lower run(s))" % len(children)) if stack else ""),
              file=sys.stderr)
        record = performer(run, budget=budget, stamp=options.stamp, dry_run=options.dry_run)
    except post_hoc.PostHocRefused as refusal:
        print("refused: %s" % refusal, file=sys.stderr)
        if options.json:
            print(json.dumps({"refused": refusal.reason, "detail": refusal.detail,
                              "message": str(refusal)}, indent=2, default=str))
        return REFUSED
    if options.json:
        print(json.dumps(record, indent=2, default=str))
    else:
        print(summary(record, stack=stack, dry_run=options.dry_run))
    return 0


def summary(record: dict, *, stack: bool, dry_run: bool) -> str:
    """What an operator reads back: the few fields that decide what happened."""
    lines = []
    if stack:
        lines.append("lower runs finalized: %d" % len(record.get("finalized") or {}))
        for path, answer in sorted((record.get("finalized") or {}).items()):
            lines.append("  %s -> ok=%s" % (path, (answer or {}).get("ok")))
        for path, reason in sorted((record.get("refused") or {}).items()):
            lines.append("  %s -> refused: %s" % (path, reason))
        upper = record.get("upper_layer") or {}
        lines.append("upper layer: not finalized (%s)" % (upper.get("refused") or upper.get("note")))
        return "\n".join(lines)
    if dry_run:
        lines.append("admitted, nothing written")
        lines.append("ending: %s" % json.dumps(record.get("report"), sort_keys=True))
        lines.append("gate attempts: %s" % record.get("gate_attempts"))
        lines.append("would write %d receipt label(s): %s"
                     % (len(record.get("labels") or []), ", ".join(record.get("labels") or [])))
        check = record.get("launch_check") or {}
        lines.append("launch check: configuration loaded and checked=%s; parent link opened: %s"
                     " (recorded child: %s)" % (check.get("config_checked"),
                                                 check.get("parent_link") or "none",
                                                 check.get("recorded_child_control")))
        if check.get("not_exercised"):
            lines.append("not exercised by the dry run: " + "; ".join(check["not_exercised"]))
        return "\n".join(lines)
    finalization = record.get("task_finalization") or {}
    lines.append("finalization ok: %s" % finalization.get("ok"))
    if "selected_attempt_id" in finalization:
        lines.append("selected: %s (by %s)" % (finalization.get("selected_attempt_id"),
                                               finalization.get("selected_by")))
    if record.get("held_out") is not None:
        lines.append("held out: %s" % json.dumps(record["held_out"], sort_keys=True))
    lines.append("the run's own verdict is unchanged: ok=%s" % record.get("ok"))
    return "\n".join(lines)


if __name__ == "__main__":
    sys.exit(main())
