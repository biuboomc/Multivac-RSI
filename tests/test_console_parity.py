"""The consoles do what the command line does, measured rather than asserted.

v0.2 asks that the page and the terminal console can do everything the command
line can -- look, operate, start, clean up. A claim like that rots the moment
someone adds a subcommand, so the table in ``docs/CONSOLE_PARITY.md`` is
generated from this list and this test checks every row against the source.

A row's token is a call site, not a name in a comment: ``"/api/desk"`` is the
route the page serves, ``pending_for_run(`` is the call the terminal makes.
"""
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "docs/CONSOLE_PARITY.md"

#: (what it is, the command line, a token proving the terminal reaches it,
#:  a token proving the page does). None means "not a console action".
ROWS = [
    ("list runs", "python -m multivac_rsi.runs", "list_facts(", '"/api/runs"'),
    ("storage status", "multivac_rsi.storage status", "shutil.disk_usage(", '"/api/storage"'),
    ("release one run", "multivac_rsi.storage release", "storage.release(", '"/api/release"'),
    ("release a group", "(no command line)", "release_group(", '"/api/release-group"'),
    ("reclaim a whole root", "multivac_rsi.storage reclaim", "reclaim_all(", '"/api/reclaim"'),
    ("collect the store", "multivac_rsi.storage gc", "storage.gc(", '"/api/collect"'),
    ("restore from trash", "multivac_rsi.storage gc --restore", "storage.restore(", '"/api/restore"'),
    ("pin / unpin a run", "multivac_rsi.storage pin / unpin", "storage.pin(", '"/api/pin"'),
    ("start a run", "multivac-rsi-run CONFIG", "start_run(", '"/api/launch"'),
    ("stop a run", "(signal the controller)", "stop_run(", '"/api/stop"'),
    ("repeat a run", "(re-run the config)", "clone_run(", '"/api/clone"'),
    ("read a run's journal", "(read the files)", "narrative(", '"/api/journal/"'),
    ("compare runs", "(read the files)", "compare_screen(", '"/api/compare"'),
    ("list outside steps", "multivac_rsi.human_step list", "pending_for_run(", '"/api/desk"'),
    ("answer an outside step", "multivac_rsi.human_step report",
     "human_step.report(", "human_step.report("),
    # Building and pushing images wants docker, registry credentials and
    # minutes to tens of minutes. That is a deployment action, not a console's.
    ("build framework images", "multivac-rsi-images prepare", None, None),
    ("resolve a wheelhouse", "multivac-rsi-images resolve", None, None),
]


@pytest.fixture(scope="module")
def sources():
    return ((ROOT / "src/multivac_rsi/runs.py").read_text(encoding="utf-8"),
            (ROOT / "src/multivac_rsi/runs_web.py").read_text(encoding="utf-8"))


@pytest.mark.parametrize("what, _cli, terminal, page", ROWS,
                         ids=[row[0].replace(" ", "-") for row in ROWS])
def test_both_consoles_reach_it(what, _cli, terminal, page, sources):
    tui, web = sources
    if terminal is not None:
        assert terminal in tui, f"the terminal console cannot {what}"
    if page is not None:
        assert page in web, f"the page cannot {what}"


def test_the_document_lists_every_row():
    """The table is the deliverable; this is what keeps it from drifting."""
    text = DOC.read_text(encoding="utf-8")
    for what, cli, _t, _p in ROWS:
        assert what in text, f"docs/CONSOLE_PARITY.md does not mention {what}"
        assert cli in text, f"docs/CONSOLE_PARITY.md does not give the command line for {what}"


def test_the_document_claims_no_gap_this_test_does_not_check():
    """Every bold 否 would be a gap; there should be none left."""
    assert "**否**" not in DOC.read_text(encoding="utf-8")
