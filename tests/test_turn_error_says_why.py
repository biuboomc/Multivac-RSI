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


def test_a_missing_engine_says_which_binaries_it_looked_for(tmp_path):
    """A refusal is actionable only once it says what it searched for.

    The reader of this line is deciding whether to rebuild an image or fix a
    PATH, and the engine is the only thing that knows which executables would
    have satisfied it -- ``binary_candidates`` is per engine and two of them
    accept more than one name. It deliberately does not name the image: a
    runner in a container is not told its own image, and the host that leased
    it journals that on ``agent_session_start``.
    """
    from multivac_rsi.runner.cli_glue import CliHarnessGlue

    class Ghost(CliHarnessGlue):
        engine_id = "ghost-code"
        binary_candidates = ("ghost-code", "ghostc")
        install_env = "RSI_GHOST_HOME"

    harness = Ghost()
    harness.start(workdir=tmp_path, config={})
    assert harness.resolve_binary() is None, "the premise: no such binary on this host"
    result = harness.run_turn("hello")
    assert result.status == "error" and result.error_kind == "harness_not_installed"
    assert "ghost-code" in result.error and "ghostc" in result.error
    assert "@sha256:" not in result.error, "the runner does not know its image; it must not guess one"


def test_the_refusal_names_the_places_the_search_really_looks_in(tmp_path, monkeypatch):
    """The sentence and the search were written twice and said different things.

    Three ways, each a case somebody meets: an engine that declares no install
    prefix was offered ``$INSTALL_PREFIX``, which nothing reads; an engine whose
    prefix variable is declared but unset was told its prefix had been searched,
    and that is the one root ``resolve_binary`` leaves out; and
    ``/opt/harness/<engine_id>``, which is always searched, was named in neither.
    The first is reachable the moment an engine inherits the base default --
    today's five all declare one, so the message was right by luck.

    So the places in the message are the list the search is built from, and this
    holds that for all three environments. The other half of the equality -- that
    the search really reads that list -- is the test below.
    """
    from multivac_rsi.runner.cli_glue import CliHarnessGlue

    class Bare(CliHarnessGlue):
        engine_id = "bare-code"
        binary_candidates = ("bare-code",)

    class Declared(CliHarnessGlue):
        engine_id = "ghost-code"
        binary_candidates = ("ghost-code", "ghostc")
        install_env = "RSI_GHOST_HOME"

    def refusal(harness, room):
        room.mkdir(parents=True, exist_ok=True)
        harness.start(workdir=room, config={})
        assert harness.resolve_binary() is None, "the premise: no such binary on this host"
        return harness.run_turn("hello").error

    def places(text):
        return text.split(" on PATH and under ", 1)[1].split(";")[0].split(", ")

    # (i) No install prefix declared: the message offers no variable at all.
    monkeypatch.delenv("RSI_GHOST_HOME", raising=False)
    bare = Bare()
    text = refusal(bare, tmp_path / "bare")
    assert "INSTALL_PREFIX" not in text, text
    assert places(text) == [str(root) for root in bare.search_prefixes()]
    assert "/opt/harness/bare-code" in places(text), text

    # (ii) Declared and unset: the root is not claimed, and the reason is named.
    unset = Declared()
    text = refusal(unset, tmp_path / "unset")
    assert places(text) == [str(root) for root in unset.search_prefixes()]
    assert text.endswith("; $RSI_GHOST_HOME is not set"), text
    assert not any("ghost-home" in place.lower() for place in places(text)), text

    # (iii) Declared and set: that root is first, and nothing says it is unset.
    home = tmp_path / "ghost-home"
    monkeypatch.setenv("RSI_GHOST_HOME", str(home))
    installed = Declared()
    text = refusal(installed, tmp_path / "set")
    assert places(text) == [str(root) for root in installed.search_prefixes()]
    assert places(text)[0] == str(home), text
    assert "is not set" not in text, text
    # Always searched, in every one of the three.
    assert "/opt/harness/ghost-code" in places(text) and "/opt/harness" in places(text)


def test_the_search_reads_the_same_list_it_names(tmp_path):
    """The other half: a sentence derived from a list nobody searches is no better.

    Proved by putting the binary under a root only ``search_prefixes`` returns,
    rather than by watching the filesystem calls -- if ``resolve_binary`` looked
    anywhere else, it would not find this.
    """
    import os
    from multivac_rsi.runner.cli_glue import CliHarnessGlue

    class Ghost(CliHarnessGlue):
        engine_id = "ghost-code"
        binary_candidates = ("ghostc",)

    root = tmp_path / "only-here"
    (root / "bin").mkdir(parents=True)
    binary = root / "bin/ghostc"
    binary.write_text("#!/bin/sh\n", encoding="utf-8")
    binary.chmod(0o755)

    harness = Ghost()
    assert harness.resolve_binary() is None, "the premise: not findable before"
    harness.search_prefixes = lambda: [root]  # type: ignore[method-assign]
    assert harness.resolve_binary() == str(binary)
    assert os.access(binary, os.X_OK)
