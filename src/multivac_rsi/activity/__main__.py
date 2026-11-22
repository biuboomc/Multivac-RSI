"""Print what a recorded run did: ``python -m multivac_rsi.activity RUN_DIR``.

Reads the run directory and nothing else; starts nothing, writes nothing.
The summary goes to standard output as one JSON object; ``--rows`` prints the
rows instead, one JSON object per line, optionally only those of ``--kind``.

What a tool gave back and what the Agent thought are folded in those rows:
their ``output`` keeps its length and whether it was cut, its text is
``null`` and it says ``"folded": true``. A tool's output is the likeliest
place for a whole credentials file to come back, and redaction does not
catch every shape (docs/ACTIVITY.md); thinking is long. ``--show-output`` and
``--show-thinking`` print them. What the Agent said is printed: it is the
conversation of the run.

The summary also says, under ``inferred``, how many tool calls the rule
table judged (the calls of the engines it is on for), how many it left
unknown and which engines with calls it is off for; the per-call answer --
which of observe / change / experiment, or unknown -- is in ``--inferred``,
one JSON object per line, each pointing at its row by ``seq``. Its engine
table is cut to the engines that made a call; the library answer keeps every
measured engine. These are inferred, not recorded (docs/ACTIVITY.md).
``--no-inferred`` leaves inference out.

``--survey`` takes a runs root instead and reports how well every run under
it can be read -- per engine, what its reader read and what it could not --
as counts, with no row's content.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from multivac_rsi.activity import AGENT_TEXT, KINDS, TOOL, read_run, survey
from multivac_rsi.activity import inferred
from multivac_rsi.activity.native import THINKING


def folded(row: dict, *, show_output: bool, show_thinking: bool) -> dict:
    """``row`` as printed: a tool's output or a thought folded to its size unless asked for."""
    output = row.get("output")
    if not output:
        return row
    if row["kind"] == TOOL and not show_output or row["kind"] == AGENT_TEXT and row["name"] == THINKING and not show_thinking:
        return {**row, "output": {**output, "text": None, "folded": True}}
    return row


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m multivac_rsi.activity", description=__doc__.splitlines()[0])
    parser.add_argument("run", type=Path, help="a run directory (with --survey: a runs root)")
    parser.add_argument("--survey", action="store_true",
                        help="read every run under the given root and report what could and could not be read")
    parser.add_argument("--rows", action="store_true", help="print the rows, one JSON object per line")
    parser.add_argument("--kind", choices=KINDS, help="with --rows, only rows of this kind")
    parser.add_argument("--show-output", action="store_true", help="with --rows, print what each tool gave back")
    parser.add_argument("--show-thinking", action="store_true", help="with --rows, print the Agent's plain-text thinking")
    parser.add_argument("--layer", type=int, default=None, help="the layer this run is, when the caller knows")
    parser.add_argument("--inferred", action="store_true",
                        help="print the inferred calls, one JSON object per line (inferred by rule, not recorded)")
    parser.add_argument("--no-inferred", action="store_true", help="leave the inferred blocks out")
    args = parser.parse_args(argv)
    if not args.run.is_dir():
        parser.error("not a directory: %s" % args.run)
    if args.inferred and (args.rows or args.survey or args.no_inferred):
        parser.error("--inferred prints the inferred calls alone; not with --rows, --survey or --no-inferred")
    if args.survey:
        sys.stdout.write(json.dumps(survey(args.run), ensure_ascii=False, indent=2) + "\n")
        return 0
    answer = read_run(args.run, layer=args.layer, infer=args.inferred or not (args.no_inferred or args.rows))
    if args.inferred:
        for call in answer["inferred"]["calls"]:
            sys.stdout.write(json.dumps(call, ensure_ascii=False) + "\n")
    elif args.rows:
        for row in answer["rows"]:
            if args.kind in (None, row["kind"]):
                row = folded(row, show_output=args.show_output, show_thinking=args.show_thinking)
                sys.stdout.write(json.dumps(row, ensure_ascii=False) + "\n")
    else:
        summary = dict(answer["summary"])
        if "inferred" in answer:
            # What the section says about itself, with the counts in place of the list of calls.
            # Only the engines that made a call are listed (inferred.shown); --inferred and the API keep all.
            section = inferred.shown(answer["inferred"], answer["rows"])
            summary["inferred"] = {**{key: value for key, value in section.items() if key != "calls"},
                                   **summary["inferred"]}
        sys.stdout.write(json.dumps({"schema": answer["schema"], "run": answer["run"], **summary},
                                    ensure_ascii=False, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
