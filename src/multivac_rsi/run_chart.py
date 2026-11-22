"""Block-character charts for the runs console.

Pure functions over numbers: they return lines of text, touch no terminal and
know nothing about curses, so the shapes they draw can be asserted directly.

A research curve is a step function -- a score holds until the next submission
improves it -- so it is drawn as a filled area rather than a joined line, which
keeps it readable at eight pixels per character cell. Eighth-blocks are used for
the partial cell at the top of each column; they render in any font that has the
Block Elements range, which is what a terminal over ssh can be relied on to have.
"""

from __future__ import annotations

#: Partial-cell fills, from empty to full: one eighth per step.
EIGHTHS = " ▁▂▃▄▅▆▇█"
#: Sparkline levels: the same ramp without the empty cell, so a value always shows.
SPARKS = "▁▂▃▄▅▆▇█"


def _finite(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and value == value and abs(value) != float("inf")


def step_samples(points, width: int) -> list:
    """Sample a step function at ``width`` evenly spaced positions.

    ``points`` are (x, y) pairs; each y holds from its x until the next. A
    column before the first point is None, which the caller draws as blank.
    """
    usable = sorted(((x, y) for x, y in points if _finite(x) and _finite(y)), key=lambda p: p[0])
    if width < 1 or not usable:
        return [None] * max(0, width)
    low, high = usable[0][0], usable[-1][0]
    if high <= low:
        return [usable[-1][1]] * width
    samples, index = [], 0
    for column in range(width):
        at = low + (high - low) * column / max(1, width - 1)
        while index + 1 < len(usable) and usable[index + 1][0] <= at:
            index += 1
        samples.append(usable[index][1])
    return samples


def area(values, *, width: int, height: int, low=None, high=None) -> list:
    """Fill under ``values``, as ``height`` lines of ``width`` cells, top line first.

    The lowest value draws as one eighth rather than as nothing, so a stretch
    that has not improved yet is still a line you can follow; a blank column
    would read as missing data, which is a different thing.

    An all-equal series is drawn as a half-height band: a flat line at the floor
    would read as zero, and a flat line at the ceiling as a maximum, and it is
    neither.
    """
    if width < 1 or height < 1:
        return []
    numbers = [value for value in values if _finite(value)]
    if not numbers:
        return [" " * width for _ in range(height)]
    floor = min(numbers) if low is None else low
    ceiling = max(numbers) if high is None else high
    steps = height * 8
    if ceiling <= floor:
        levels = [steps // 2 if _finite(value) else None for value in values]
    else:
        levels = [1 + round((value - floor) / (ceiling - floor) * (steps - 1)) if _finite(value) else None
                  for value in values]
    lines = []
    for row in range(height):
        # Row 0 is the top; each row covers eight of the level steps.
        base = (height - 1 - row) * 8
        cells = []
        for level in levels[:width]:
            if level is None:
                cells.append(" ")
            else:
                cells.append(EIGHTHS[min(8, max(0, level - base))])
        cells += [" "] * (width - len(cells))
        lines.append("".join(cells))
    return lines


def sparkline(values, width: int | None = None) -> str:
    """One line standing in for a series: its shape, not its numbers."""
    numbers = [value for value in values if _finite(value)]
    if not numbers:
        return ""
    if width is not None and width > 0 and len(numbers) > width:
        # Keep the ends and thin the middle, so the first and last point survive.
        step = (len(numbers) - 1) / (width - 1) if width > 1 else 1
        numbers = [numbers[round(index * step)] for index in range(width)]
    floor, ceiling = min(numbers), max(numbers)
    if ceiling <= floor:
        return SPARKS[len(SPARKS) // 2] * len(numbers)
    span = len(SPARKS) - 1
    return "".join(SPARKS[round((value - floor) / (ceiling - floor) * span)] for value in numbers)


def axis(low, high, width: int, *, unit=lambda value: f"{value:.4g}") -> str:
    """A one-line x axis: the first and last value, spread over ``width``; one value when they are the same."""
    if width < 3:
        return " " * max(0, width)
    left, right = unit(low), unit(high)
    if high <= low or left == right:
        return left[:width].ljust(width)
    if len(left) + len(right) + 1 > width:
        return ("…" + right)[-width:]
    return left + " " * (width - len(left) - len(right)) + right


def ticks(positions, low, high, width: int, mark: str = "╷") -> str:
    """Mark where each event falls on the same scale the chart used."""
    if width < 1:
        return ""
    row = [" "] * width
    if high <= low:
        row[0] = mark
        return "".join(row)
    for position in positions:
        if not _finite(position):
            continue
        column = round((position - low) / (high - low) * (width - 1))
        if 0 <= column < width:
            row[column] = mark
    return "".join(row)


__all__ = ["EIGHTHS", "SPARKS", "area", "axis", "sparkline", "step_samples", "ticks"]
