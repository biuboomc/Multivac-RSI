"""A key hint nobody can see is a key nobody has.

The terminal console's footer is cut to the terminal's width, and it had grown
to 237 characters: `o desk` needed a 190-column terminal to be on screen at
all, and `D reclaim all` was past the end of an ordinary one too. Driven in a
real pty at 80 columns the footer now reads

    enter watch . d release . o desk . n new . x stop . / filter . ...

and at 160 it keeps fourteen hints. What a narrow terminal loses is the tail,
in a stated order, rather than whichever hint the cut landed in.
"""
import pytest

from multivac_rsi.runs import SEPARATOR, fit_hints

HINTS = ["enter watch", "d release", "o desk", "n new", "x stop", "/ filter",
         "s sort:started", "t by:none", "z sizes:off", "c pick", "y clone",
         "T tasks", "p pin", "P keep", "g collect", "G restore",
         "D reclaim all", "w web", "? connection help", "r reload", "q quit"]


@pytest.mark.parametrize("width", [20, 40, 60, 80, 100, 120, 160, 200, 240, 400])
def test_it_never_writes_past_the_room_it_was_given(width):
    assert len(fit_hints(HINTS, width)) <= width


def test_everything_fits_when_there_is_room():
    assert fit_hints(HINTS, 500) == SEPARATOR.join(HINTS)
    assert "..." not in fit_hints(HINTS, 500)


def test_what_is_dropped_is_the_tail_and_it_says_so():
    narrow = fit_hints(HINTS, 60)
    assert narrow.endswith("...")
    assert "enter watch" in narrow and "q quit" not in narrow


def test_the_newest_keys_survive_an_ordinary_terminal():
    """This is the whole point: both were off the end of an 80-column screen."""
    assert "o desk" in fit_hints(HINTS, 79)
    # D reclaim all is rarer, so it sits further down -- but a wide terminal
    # must still show it, which is where it used to fall off.
    assert "D reclaim all" in fit_hints(HINTS, 237)


def test_a_hint_is_never_cut_through_the_middle():
    for width in range(10, 260):
        shown = fit_hints(HINTS, width)
        for part in shown.split(SEPARATOR):
            assert part == "..." or part in HINTS, (width, part)


def test_an_absent_hint_is_skipped_so_a_caller_need_not_build_two_lists():
    assert fit_hints(["a", "", None, "b"], 100) == "a" + SEPARATOR + "b"


def test_no_room_at_all_writes_nothing_past_it():
    assert fit_hints(HINTS, 0) == ""
    assert len(fit_hints(HINTS, 2)) <= 2
