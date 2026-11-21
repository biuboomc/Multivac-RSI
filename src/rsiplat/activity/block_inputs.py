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

The input canary (:data:`CANARY`) holds made-up calls and what the whole chain -- the record's reading,
redaction and cuts, then :func:`call_inputs` -- must make of each. It guards what this module cannot: the
redaction and the readers it does not own (docs/ACTIVITY.md, the canary's procedure).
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


# ---------------------------------------------------------------------- the input canary
#: Every secret below is made up and starts with "madeUp" (split in two so no scanner mistakes it for a
#: live one); a test checks that none of them survives the chain. The by-value one is the secret the
#: canary's reading holds, as a run's reading holds the process's own.
CANARY_SECRET = "madeUpByValue" + "Secret31"
#: ``(what it guards, tool, the call's arguments, what the tool gave back)``. The first eight each reach
#: one family of redaction; the last two pin the measured cuts.
CANARY = (
    ("by value", "bash", {"command": "python run.py --seed 3 --note " + CANARY_SECRET + " --verbose"}, "ok"),
    ("NAME=value", "bash", {"command": "API_TOKEN=" + "madeUpAssign" + "Value12 python train.py --verbose"}, "ok"),
    ("request header", "bash",
     {"command": 'curl --verbose -H "Authorization: Bearer ' + "madeUpBearer" + '9876" https://example.invalid/v1'},
     "{}"),
    ("arguments by name", "edit",
     {"file_path": "/w/settings.env", "content": "PASSWORD=" + "madeUpEdit" + "Pw77\nDEBUG=1"}, "edited"),
    ("dotted name", "bash", {"command": "python3 set.py db.password=" + "madeUpDotted" + "777 --verbose"}, "ok"),
    ("published shape", "bash", {"command": "echo " + "sk" + "-madeUp0Canary1Value2Shape3 | wc -c"}, "36"),
    ("netrc", "bash",
     {"command": "printf 'machine example.invalid login bob password " + "madeUpNetrc" + "42\\n' >> netrc.txt"}, ""),
    ("YAML field", "bash", {"command": "cat > cfg.yaml <<'EOF'\napi_key: " + "madeUpYaml" + "Key55\nmode: fast\nEOF"}, ""),
    ("command over 4000", "bash", {"command": "echo " + "y" * 4100 + " && python train.py --verbose"}, "ok"),
    ("output head and tail", "write_stdin", {"chars": "", "session_id": 7},
     "Output:\nstep 1 begins\n" + "a" * 3200 + "\n" + "b" * 1800 + "\nstep 9 ends"),
)
#: What :func:`call_inputs` gives for each, as ``json.dumps(..., ensure_ascii=False, sort_keys=True)``.
CANARY_EXPECTED = {
    "by value": '["bash", "python run.py --seed 3 --note [REDACTED] --verbose", {}, "ok"]',
    "NAME=value": '["bash", "API_TOKEN=[REDACTED] python train.py --verbose", {}, "ok"]',
    "request header":
        '["bash", "curl --verbose -H \\"Authorization: Bearer [REDACTED]\\" https://example.invalid/v1", {}, "{}"]',
    "arguments by name":
        '["edit", "/w/settings.env", {"content": "PASSWORD=[REDACTED]\\nDEBUG=1", "file_path": "/w/settings.env"}, '
        '"edited"]',
    "dotted name": '["bash", "python3 set.py db.password=[REDACTED] --verbose", {}, "ok"]',
    "published shape": '["bash", "echo [REDACTED] | wc -c", {}, "36"]',
    "netrc": '["bash", "printf \'machine example.invalid login bob password [REDACTED]\' >> netrc.txt", {}, ""]',
    "YAML field": '["bash", "cat > cfg.yaml <<\'EOF\'\\napi_key: [REDACTED]\\nmode: fast\\nEOF", {}, ""]',
    "command over 4000": '["bash", "echo ' + "y" * 3995 + '\u2026 (+134 chars)", {}, "ok"]',
    "output head and tail":
        '["write_stdin", "{\\"chars\\": \\"\\", \\"session_id\\": 7}", {}, "Output:\\nstep 1 begins\\n'
        + "a" * 2978 + '\\n\u2026 (1035 characters not shown) \u2026\\n' + "b" * 988 + '\\nstep 9 ends"]',
}
