"""The chart primitives draw the shape the numbers have."""

from multivac_rsi.run_chart import EIGHTHS, area, axis, sparkline, step_samples, ticks


def test_a_step_function_holds_its_value_until_the_next_point():
    samples = step_samples([(0, 1.0), (10, 2.0)], 11)
    assert samples[0] == 1.0 and samples[-1] == 2.0
    assert samples.count(1.0) == 10 and samples.count(2.0) == 1


def test_a_single_point_fills_the_width_and_an_empty_series_is_blank():
    assert step_samples([(5, 0.5)], 4) == [0.5] * 4
    assert step_samples([], 3) == [None, None, None]
    assert area([], width=4, height=2) == ["    ", "    "]


def test_the_area_rises_with_the_values_and_fills_from_the_bottom():
    rows = area([0.0, 0.5, 1.0], width=3, height=2)
    assert len(rows) == 2 and all(len(row) == 3 for row in rows)
    # The lowest value leaves the top row empty; the highest fills it.
    assert rows[0][0] == " " and rows[0][2] == EIGHTHS[8]
    assert rows[1][2] == EIGHTHS[8]


def test_the_lowest_value_still_draws_so_a_flat_stretch_is_not_invisible():
    """Most of a research curve has not improved yet; a blank column reads as no data."""
    rows = area([0.0, 1.0], width=2, height=2)
    assert rows[-1][0] == EIGHTHS[1], "the minimum must draw as one eighth, not as nothing"
    assert rows[-1][1] == EIGHTHS[8]


def test_an_unvarying_series_is_drawn_as_a_band_not_as_zero_or_as_full():
    """A flat line at the floor reads as nothing achieved, which is a different claim."""
    rows = area([0.3, 0.3, 0.3], width=3, height=2)
    assert rows[0] == "   " or set(rows[0]) != {EIGHTHS[8]}
    assert set(rows[-1]) == {EIGHTHS[8]}


def test_a_series_is_drawn_on_its_own_range_wherever_it_sits():
    """A gap task's scores are negative; the range is the series', not zero-based."""
    rows = area([-0.22, -0.15, -0.13], width=3, height=2)
    # The largest value fills, the smallest shows as the floor, whatever the signs.
    assert rows[-1][2] == EIGHTHS[8] and rows[0][0] == " "
    assert rows[-1][0] == EIGHTHS[1] and rows[0][2] == EIGHTHS[8]


def test_plotting_a_minimised_metric_upside_down_puts_the_best_score_highest():
    """Height must mean better: a solver task improves by getting smaller."""
    scores = [-0.13, -0.15, -0.22]          # improving, for a minimised gap
    raw = area(scores, width=3, height=2)
    flipped = area([-value for value in scores], width=3, height=2)
    # Plotted raw, the best score is the shortest column -- progress inverted.
    assert raw[-1][2] == EIGHTHS[1], "plotted raw, the best score is the shortest column"
    # Negated, the best score is the tallest, which is how the console draws it.
    assert flipped[-1][2] == EIGHTHS[8] and flipped[0][2] == EIGHTHS[8]


def test_a_sparkline_keeps_both_ends_when_it_has_to_thin_the_middle():
    line = sparkline(list(range(100)), 10)
    assert len(line) == 10
    assert line[0] == "\u2581" and line[-1] == "\u2588"
    assert sparkline([]) == ""
    assert len(set(sparkline([2.0, 2.0, 2.0]))) == 1


def test_the_axis_and_the_ticks_share_the_charts_scale():
    assert axis(0, 1000, 20).startswith("0") and axis(0, 1000, 20).endswith("1000")
    marks = ticks([0, 500, 1000], 0, 1000, 11)
    assert marks[0] == "\u2577" and marks[5] == "\u2577" and marks[10] == "\u2577"
    # A degenerate range still marks the start rather than dividing by zero.
    assert ticks([5], 5, 5, 4)[0] == "\u2577"
