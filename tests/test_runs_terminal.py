"""The terminal console at three widths, without colour, without Unicode, and in the README's eight colours.

A place on the loop is told recorded or inferred by a glyph and a word, a direction by an arrow, a failure by
weight; none of it by colour alone. Below UTF-8 the same screen is drawn in ASCII and keeps those differences.
"""
from __future__ import annotations

import pytest

from rsiplat import runs
from rsiplat.runs import (EIGHT, Console, Glyphs, Palette, card_lines, list_columns, nearest_xterm, put,
                          thousandths, tick_labels, unicode_terminal, xterm_rgb)
from tests.test_runs_console import Screen, plain_run

README_EIGHT = {"#1B2C56", "#243D6C", "#4D7298", "#93A8C7", "#B5D2EC", "#C89F32", "#F2C94C", "#F3EAD0"}


@pytest.fixture(autouse=True)
def _private_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg-cache"))
    yield
    Glyphs.ascii = False


def a_card(**changes) -> dict:
    card = {"run": "iea37-demo", "task": "iea37_wind_layout", "driver": "dsh / flash", "layers": 1, "lap": 2,
            "best": 0.2111, "direction": "minimize", "metric": "gap", "attempts": 1, "summarised": True,
            "steps": [[0, 0.3], [6_000_000, 0.2111]],
            "ring": {"position": "change", "block": "change", "how_known": "inferred", "lap": None},
            "tokens": {"spent": 6_500_000, "limit": 13_000_000},
            "last": {"text": "bash python solve.py --seed 3", "at": "2026-11-21T19:00:00Z"}}
    card.update(changes)
    return card


# ------------------------------------------------------------------ palette
class FakeCurses:
    """The calls Palette makes, recorded."""

    A_BOLD = 1 << 21
    error = Exception

    def __init__(self, *, colours: int, change: bool, has: bool = True):
        self.COLORS, self.change, self.has = colours, change, has
        self.defined, self.pairs, self.started = {}, {}, False

    def has_colors(self):
        return self.has

    def start_color(self):
        self.started = True

    def use_default_colors(self):
        pass

    def can_change_color(self):
        return self.change

    def init_color(self, slot, r, g, b):
        self.defined[slot] = (r, g, b)

    def init_pair(self, index, fg, bg):
        self.pairs[index] = fg

    def color_pair(self, index):
        return index << 8


def test_the_terminal_palette_is_the_eight():
    assert set(EIGHT.values()) == README_EIGHT
    assert set(Palette.COLOURS.values()) <= set(EIGHT)
    assert {Palette.COLOURS[name] for name in ("observe", "change", "experiment")} == {"sky", "gold", "cream"}
    assert set(Palette.NAMES) == set(Palette.COLOURS)


def test_a_terminal_that_can_define_colours_is_given_the_eight_themselves(monkeypatch):
    fake = FakeCurses(colours=256, change=True)
    monkeypatch.setattr(runs, "curses", fake)
    palette = Palette(environ={"TERM": "xterm-256color"})
    assert palette.mode == "defined"
    assert sorted(fake.defined) == list(range(16, 24)), "above the sixteen a theme sets"
    assert set(fake.defined.values()) == {thousandths(colour) for colour in README_EIGHT}
    assert set(fake.pairs.values()) <= set(fake.defined)
    assert len(fake.pairs) == len(Palette.NAMES)


def test_a_256_colour_terminal_gets_the_nearest_xterm_entries(monkeypatch):
    fake = FakeCurses(colours=256, change=False)
    monkeypatch.setattr(runs, "curses", fake)
    palette = Palette(environ={"TERM": "xterm-256color"})
    assert palette.mode == "xterm-256" and not fake.defined
    assert set(fake.pairs.values()) <= {nearest_xterm(colour) for colour in README_EIGHT}
    # Nearest means nearest: no entry of the cube or the greys is closer to the colour than the one chosen.
    for colour in README_EIGHT:
        wanted = tuple(int(colour[i:i + 2], 16) for i in (1, 3, 5))
        chosen = sum((a - b) ** 2 for a, b in zip(xterm_rgb(nearest_xterm(colour)), wanted))
        assert all(chosen <= sum((a - b) ** 2 for a, b in zip(xterm_rgb(index), wanted)) for index in range(16, 256))
    assert xterm_rgb(16) == (0, 0, 0) and xterm_rgb(231) == (255, 255, 255) and xterm_rgb(232) == (8, 8, 8)


@pytest.mark.parametrize("environ, fake, mode", [
    ({"TERM": "xterm"}, FakeCurses(colours=8, change=False), "attributes"),
    ({"TERM": "xterm", "NO_COLOR": "1"}, FakeCurses(colours=256, change=True), "none"),
    ({"TERM": "dumb"}, FakeCurses(colours=256, change=True), "none"),
    ({"TERM": "xterm"}, FakeCurses(colours=256, change=True, has=False), "none"),
])
def test_without_colour_there_is_bold_and_dim_and_no_pair(monkeypatch, environ, fake, mode):
    monkeypatch.setattr(runs, "curses", fake)
    palette = Palette(environ=environ)
    assert palette.mode == mode and not fake.pairs and not fake.defined
    assert fake.started == (mode == "attributes")
    # A failure is bold whatever the terminal can do; the rest is the attribute asked for.
    assert palette("bad") == fake.A_BOLD and palette("good", 4) == 4


# -------------------------------------------------------------------- glyphs
@pytest.mark.parametrize("encoding, drawn", [("UTF-8", True), ("utf8", True), ("utf_8", True),
                                             ("ANSI_X3.4-1968", False), ("ISO-8859-1", False), ("", False)])
def test_only_a_utf8_terminal_is_drawn_in_unicode(encoding, drawn):
    assert unicode_terminal(encoding) is drawn


def test_ascii_keeps_recorded_and_inferred_apart():
    screen = Screen(height=6, width=200)
    Glyphs.ascii = True
    for y, card in enumerate((a_card(), a_card(ring={"block": "observe", "how_known": "recorded"}))):
        put(screen, y, 0, card_lines(card, 200)[0][0])
    inferred, recorded = screen.lines[0], screen.lines[1]
    assert inferred.isascii() and recorded.isascii()
    assert ": inferred" in inferred and "| recorded" in recorded
    assert "( ) change" in inferred and "v" in inferred.split("best ")[1][:9], "the direction is still an arrow"
    assert "?" not in inferred + recorded, "every glyph the card draws has an ASCII form"


# -------------------------------------------------------------------- widths
def test_the_columns_shed_task_then_started_then_all_but_three():
    assert list_columns(170) == list_columns(120) == runs.FULL_COLUMNS
    assert "task" not in list_columns(119) and "started" not in list_columns(119) and "driver" in list_columns(119)
    assert "task" not in list_columns(80) and "scored" in list_columns(80)
    assert list_columns(79) == ("run", "state", "best")


@pytest.mark.parametrize("width, card_rows", [(140, 1), (100, 2), (70, 1)])
def test_running_runs_take_one_line_two_lines_or_a_count(tmp_path, width, card_rows):
    runs_root, store = tmp_path / "runs", tmp_path / "store"
    store.mkdir()
    plain_run(runs_root)
    console = Console(runs_root, store, quiet_s=0.0)
    console.live = set()
    console.cards = [a_card()]
    screen = Screen(height=20, width=width)
    console.draw_list(screen)
    block = [screen.lines[y] for y in range(1, 1 + card_rows)]
    header = screen.lines[1 + card_rows]
    assert header.startswith("run")
    row = next(line for line in screen.lines.values() if "single-demo" in line)
    if width < 80:
        assert block == ["1 running"]
        assert header.split() == ["run", "state", "best"]
        return
    assert "iea37-demo" in block[0] and "┆ inferred" in block[0] and "◉ change" in block[0]
    assert "best 0.2111↓" in block[-1] and "6.5M/13M" in block[-1] and "bash python" in block[-1]
    # The row's cells sit under the heading's at every width.
    shown = list_columns(width)
    start = sum(runs.COLUMN_WIDTHS[name] for name in shown[:shown.index("state")])
    assert header[start:].startswith("state") and row[start] != " " and row[start - 1] == " "
    assert ("task" in header) == (width >= 120)


def test_a_card_with_no_cap_or_place_says_so():
    text = card_lines(a_card(ring=None, tokens={"spent": 1_200_000, "limit": None}, summarised=False), 160)[0][0]
    assert "no place" in text and "1.2M tok" in text and "reading…" in text


# ------------------------------------------------------------------ the axis
@pytest.mark.parametrize("top, bottom, expected", [
    (0.40004, 0.40001, ("0.40004", "0.40001")),
    (0.4, 0.3, ("0.4", "0.3")),
    (0.5, 0.5, ("0.5", "")),
    (1.0000000001, 1.0, ("1", "1")),
])
def test_the_value_axis_labels_differ_when_the_values_do(top, bottom, expected):
    assert tick_labels(top, bottom) == expected


def test_a_curve_that_moved_in_the_fifth_digit_is_labelled_so(tmp_path):
    """The best and the lowest score agreed to four digits and the axis printed 0.4 twice."""
    console = Console(tmp_path, tmp_path, quiet_s=0.0)
    curve = {"metric": "accuracy", "direction": "maximize", "points": [
        {"kind": "reference", "stack_tokens": 0, "score": 0.40001, "best": 0.40001},
        {"kind": "candidate", "stack_tokens": 1000, "score": 0.40004, "best": 0.40004}]}
    screen = Screen(height=20, width=100)
    console.draw_curve(screen, 0, curve, 100, 4)
    labels = [screen.lines[y][:9].strip() for y in range(1, 5)]
    assert labels[0] == "0.40004" and labels[-1] == "0.40001", labels
