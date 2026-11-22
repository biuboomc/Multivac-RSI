"""What the action-block rules (:mod:`rsiplat.activity.block_rules`) read from one tool row.

The rules were measured (round 3, 2026-11-21) on tool rows exactly as :func:`rsiplat.activity.read_run`
gave them, and this module hands them the same four things the measurement did:

* ``tool`` -- the row's ``name``;
* ``command`` -- the row's ``target`` (for a shell tool, the command line);
* ``args`` -- the row's ``input`` read as JSON; ``{}`` when it is empty, is not JSON (a record cut at
  :data:`INPUT_LIMIT` is not), or is JSON but not an object;
* ``output`` -- the row's ``output.text``; the rules read it only for ``write_stdin`` with no input.

What the rules read is also held to the shape it was measured at, whatever the display limits of the
activity record later become: a command and the arguments at most :data:`INPUT_LIMIT` characters, an
output as its first :data:`OUTPUT_HEAD` and last :data:`OUTPUT_TAIL`. ``read_run`` passes rows of that
shape here; this module does not cut anything itself.

The input canary (:mod:`rsiplat.activity.block_canary`, a file and a sha256 of its own) holds made-up calls
and what the whole chain -- the record's reading, redaction and cuts, then :func:`call_inputs` -- must make
of each. It guards what this module cannot: the redaction and the readers it does not own.
"""
from __future__ import annotations

import json

#: The most of a command line and of a call's arguments the rules were measured on (the record's
#: ``TARGET_LIMIT`` / ``INPUT_LIMIT`` at the time).
INPUT_LIMIT = 4000
#: How an output was kept when the rules were measured: its head and its tail (``OUTPUT_HEAD`` /
#: ``OUTPUT_TAIL`` at the time).
OUTPUT_HEAD, OUTPUT_TAIL = 3000, 1000


def arguments(raw) -> dict:
    """A row's ``input`` as the rules take it: a dict, or ``{}``."""
    if isinstance(raw, dict):
        return raw
    try:
        value = json.loads(raw) if raw else {}
        return value if isinstance(value, dict) else {}
    except ValueError:
        return {}


def call_inputs(row: dict) -> tuple[str, str, dict, str]:
    """``(tool, command, args, output)`` for one tool row, as the rules were measured on them."""
    return (row.get("name") or "", row.get("target") or "", arguments(row.get("input")),
            (row.get("output") or {}).get("text") or "")

