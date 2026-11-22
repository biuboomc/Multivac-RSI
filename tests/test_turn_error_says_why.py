"""A failing turn carries the engine's own last words, not just a number.

The engines that require a terminal are the ones this mattered for.  Under a
PTY both of a process's streams arrive on the master, so ``stderr`` is empty
and the error was built from ``stderr`` alone -- which made every pty engine's
failure report the bare string ``exit N``.  A real run spent sixteen minutes,
made two platform calls, wrote a candidate artifact and stopped, and the whole
record of why was ``"error": "exit 1"``.
"""

import subprocess

from multivac_rsi.runner.cli_glue import _ERROR_OUTPUT_CHARS, _why_it_stopped


def test_a_clean_exit_has_nothing_to_explain():
    assert _why_it_stopped("", 0) == "exit 0"
    assert _why_it_stopped("   \n ", 3) == "exit 3"


def test_the_engines_last_words_reach_the_error():
    assert _why_it_stopped("Traceback\n  ValueError: no", 1) == "exit 1: Traceback\n  ValueError: no"


def test_a_long_transcript_keeps_its_end_and_says_so():
    spoke = "".join("line %d\n" % n for n in range(20000))
    message = _why_it_stopped(spoke, 2)
    assert message.startswith("exit 2: ...(earlier output dropped)...")
    assert message.rstrip().endswith("line 19999")
    assert len(message) < _ERROR_OUTPUT_CHARS + 200


class _Glue:
    """Only the one method under test; the engines duck-type it the same way."""
    engine_id = "probe"

    from multivac_rsi.runner.cli_glue import CliHarnessGlue as _real
    _result_from_process = _real._result_from_process


def _turn(stdout, stderr, returncode):
    process = subprocess.CompletedProcess(["probe"], returncode, stdout, stderr)
    return _Glue()._result_from_process("ask", process, binary="probe", surface_files=())


def test_a_pty_engine_reports_the_stream_it_actually_has():
    """Its output is on stdout because the PTY merged the two."""
    turn = _turn("opencode: cannot continue\n", "", 1)
    assert turn.status == "error"
    assert "opencode: cannot continue" in turn.error
    assert turn.error.startswith("exit 1: ")


def test_a_piped_engine_still_prefers_its_error_stream():
    turn = _turn("ordinary progress\n", "the real complaint\n", 1)
    assert turn.error == "exit 1: the real complaint"


def test_a_successful_turn_carries_no_error():
    assert _turn("done\n", "", 0).error is None
