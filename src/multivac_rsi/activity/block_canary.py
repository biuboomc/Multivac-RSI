"""The input canary: made-up tool calls, and what the chain in front of the action-block rules must make of each.

The chain is the record's reading, its redaction and its cuts (:mod:`rsiplat.activity`), then
:func:`rsiplat.activity.block_inputs.call_inputs`. :mod:`rsiplat.activity.inferred` runs every call below
through it, once per process, and turns inference off for every engine when one renders differently from
:data:`CANARY_EXPECTED`: the rules would then be reading something other than what they were measured on.

This file has a sha256 of its own in ``inferred.MEASURED["sources"]``, apart from ``block_inputs.py``. When
the redaction in front of the rules changes on purpose, the expected strings here are updated and only this
file's sha256 moves with them; a change to what the rules read (``call_inputs``, the measured cuts) still
moves ``block_inputs.py``'s and needs a measurement of its own. docs/ACTIVITY.md has the procedure.

What it covers: each family of redaction one call reaches (counted by the test, from the tally the reading
leaves), the two measured cuts, and how a site value is replaced. It does not cover which values of a site
profile count as addresses (:func:`rsiplat.redaction.site_addresses`, which has tests of its own): the site
value below is handed to the reading already chosen, and it is deliberately not shaped like an address, so
nothing address-shaped is ever written into the repository.
"""
from __future__ import annotations

#: Every secret below is made up and starts with "madeUp" (split in two so no scanner mistakes it for a
#: live one); a test checks that none of them survives the chain. The by-value one is the secret the
#: canary's reading holds, as a run's reading holds the process's own.
CANARY_SECRET = "madeUpByValue" + "Secret31"
#: The canary's site profile, as the reading takes one: ``{text: what it is shown as}``. A made-up value, not
#: an address; a run's reading has the site profile's own addresses here.
CANARY_SITE = {"canary-site-value-31": "{site:egress_proxy}"}
#: ``(what it guards, tool, the call's arguments, what the tool gave back)``. The first nine each reach one
#: family of redaction; the last two pin the measured cuts.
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
    ("site value", "bash", {"command": "pip download --proxy canary-site-value-31 numpy --verbose"}, "saved"),
    ("command over 4000", "bash", {"command": "echo " + "y" * 4100 + " && python train.py --verbose"}, "ok"),
    ("output head and tail", "write_stdin", {"chars": "", "session_id": 7},
     "Output:\nstep 1 begins\n" + "a" * 3200 + "\n" + "b" * 1800 + "\nstep 9 ends"),
)
#: What :func:`~rsiplat.activity.block_inputs.call_inputs` gives for each, as
#: ``json.dumps(..., ensure_ascii=False, sort_keys=True)``.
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
    "site value": '["bash", "pip download --proxy {site:egress_proxy} numpy --verbose", {}, "saved"]',
    "command over 4000": '["bash", "echo ' + "y" * 3995 + '\u2026 (+134 chars)", {}, "ok"]',
    "output head and tail":
        '["write_stdin", "{\\"chars\\": \\"\\", \\"session_id\\": 7}", {}, "Output:\\nstep 1 begins\\n'
        + "a" * 2978 + '\\n\u2026 (1035 characters not shown) \u2026\\n' + "b" * 988 + '\\nstep 9 ends"]',
}
