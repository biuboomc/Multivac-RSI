"""The benchmark-code tables must be what the script actually prints.

Two documents quote `scripts/report_benchmark_code.py`'s buckets. Nothing
compared them to the script, and they drifted: on 2026-11-11 both still said
29 files / 5255 lines movable and 3 files / 883 lines shared, while the script
printed 21 / 3436 and 11 / 2784, and both totals said 6518 against the script's
6600. `tests/test_delivery_state.py` only checked that the document *cites* the
script, which is exactly the kind of check that lets a number rot.
"""
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
SCRIPT = ROOT / "scripts/report_benchmark_code.py"
DELIVERY = ROOT / "docs/DELIVERY_STATE.md"
REFERENCES = ROOT / "docs/PLUGIN_REFERENCES.md"

#: Section header -> the bucket's row in each document. The row text is the
#: document's own wording, with the two numbers left to format, so a renamed
#: bucket fails loudly here instead of silently matching nothing.
ROWS = {
    "one benchmark's code": (
        "| Belongs to a single benchmark; movable into its task package | %d | **%d** |",
        "| Belongs to a single benchmark; movable into its task package | %d | **%d** |",
    ),
    "shared -- several evaluations or benchmarks reach it": (
        "| Shared across evaluations or benchmarks; stays in plugin distribution | %d | %d |",
        "| Shared across evaluations or benchmarks; stays in plugin distribution | %d | %d |",
    ),
}


@pytest.fixture(scope="module")
def report():
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    env.pop("PYTHONHOME", None)
    done = subprocess.run([sys.executable, str(SCRIPT)], cwd=str(ROOT), env=env,
                          capture_output=True, text=True, timeout=600)
    assert done.returncode == 0, done.stderr[-2000:]
    assert "MISMATCH" not in done.stdout, "the script says a file falls through its own buckets"
    return done.stdout


def bucket(text, header):
    """The ``-> N files, M lines`` that follows a section header."""
    start = text.index(header)
    found = re.search(r"-> (\d+) files, (\d+) lines", text[start:])
    assert found, header
    return int(found.group(1)), int(found.group(2))


def test_both_documents_quote_the_buckets_the_script_prints(report):
    delivery, references = DELIVERY.read_text(encoding="utf-8"), REFERENCES.read_text(encoding="utf-8")
    for header, (delivery_row, reference_row) in ROWS.items():
        files, lines = bucket(report, header)
        assert delivery_row % (files, lines) in delivery, (header, files, lines)
        assert reference_row % (files, lines) in references, (header, files, lines)


def test_both_documents_quote_the_total_the_script_accounts_for(report):
    found = re.search(r"(\d+) of \d+ files and (\d+) of \d+ lines accounted for", report)
    assert found, report[-500:]
    total = "| Total (excluding 1-line `__init__.py` files) | **%s** | **%s** |" % (found.group(1), found.group(2))
    for doc in (DELIVERY, REFERENCES):
        assert total in doc.read_text(encoding="utf-8"), (doc.name, total)


def test_the_prose_moves_with_the_table(report):
    """The movable bucket's line count is quoted in prose as well as in the table.

    Both documents argue about what it would take to move that code, and both
    name the number while doing it. The table was corrected once while those
    sentences kept the old figure, so the count has to appear more than once.
    """
    _files, lines = bucket(report, "one benchmark's code")
    for doc in (DELIVERY, REFERENCES):
        text = doc.read_text(encoding="utf-8")
        assert text.count(str(lines)) >= 2, (doc.name, lines, text.count(str(lines)))
