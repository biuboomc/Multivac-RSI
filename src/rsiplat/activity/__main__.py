"""Print what a recorded run did: ``python -m rsiplat.activity RUN_DIR``.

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

``--survey`` takes a runs root instead and reports how well every run under
it can be read -- per engine, what its reader read and what it could not --
as counts, with no row's content.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from rsiplat.activity import AGENT_TEXT, KINDS, TOOL, read_run, survey
from rsiplat.activity.native import THINKING


def folded(row: dict, *, show_output: bool, show_thinking: bool) -> dict:
    """``row`` as printed: a tool's output or a thought folded to its size unless asked for."""
    output = row.get("output")
    if not output:
        return row
    if row["kind"] == TOOL and not show_output or row["kind"] == AGENT_TEXT and row["name"] == THINKING and not show_thinking:
        return {**row, "output": {**output, "text": None, "folded": True}}
    return row


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m rsiplat.activity", description=__doc__.splitlines()[0])
    parser.add_argument("run", type=Path, help="a run directory (with --survey: a runs root)")
    parser.add_argument("--survey", action="store_true",
                        help="read every run under the given root and report what could and could not be read")
    parser.add_argument("--rows", action="store_true", help="print the rows, one JSON object per line")
    parser.add_argument("--kind", choices=KINDS, help="with --rows, only rows of this kind")
    parser.add_argument("--show-output", action="store_true", help="with --rows, print what each tool gave back")
    parser.add_argument("--show-thinking", action="store_true", help="with --rows, print the Agent's plain-text thinking")
    parser.add_argument("--layer", type=int, default=None, help="the layer this run is, when the caller knows")
    args = parser.parse_args(argv)
    if not args.run.is_dir():
        parser.error("not a directory: %s" % args.run)
    if args.survey:
        sys.stdout.write(json.dumps(survey(args.run), ensure_ascii=False, indent=2) + "\n")
        return 0
    answer = read_run(args.run, layer=args.layer)
    if args.rows:
        for row in answer["rows"]:
            if args.kind in (None, row["kind"]):
                row = folded(row, show_output=args.show_output, show_thinking=args.show_thinking)
                sys.stdout.write(json.dumps(row, ensure_ascii=False) + "\n")
    else:
        sys.stdout.write(json.dumps({"schema": answer["schema"], "run": answer["run"], **answer["summary"]},
                                    ensure_ascii=False, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
