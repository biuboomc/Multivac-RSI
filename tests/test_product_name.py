"""The product name and the release name have one declaration each.

``multivac_rsi`` is the Python package; **Multivac-RSI** is the product and the release
name (AC001, AC002, ...) is declared once, as ``multivac_rsi.RELEASE_NAME``. They are different names on purpose, and the pass
that renames the package is scheduled after the validation runs, so for now a
reader meets both. This test exists because that is exactly the situation in
which a name drifts: the README says one thing, the console banner another and
the release notes a third.

It does not check that the package is named ``multivac-rsi`` -- ``import multivac_rsi``
does that -- and it does not treat the release name as a version. The version a wheel
reports is ``version`` in ``pyproject.toml``, and the two are checked to be the
two different kinds of thing they are.
"""
from pathlib import Path

import multivac_rsi

REPO = Path(__file__).resolve().parents[1]


def test_the_product_and_the_release_have_one_declaration_each():
    assert multivac_rsi.PRODUCT_NAME == "Multivac-RSI"
    assert multivac_rsi.RELEASE_NAME.startswith("AC") and multivac_rsi.RELEASE_NAME[2:].isdigit()


def test_the_release_name_is_not_offered_as_a_pep_440_version():
    """A wheel reports pyproject's version; the release name is a name beside it."""
    pyproject = (REPO / "pyproject.toml").read_text(encoding="utf-8")
    assert 'version = "0.1.0"' in pyproject
    # The release name may appear in pyproject only as prose in a comment, so
    # no build backend or resolver ever sees it as a version.
    mentions = [line for line in pyproject.splitlines() if multivac_rsi.RELEASE_NAME in line]
    assert mentions, "pyproject should point a reader at the release name"
    for line in mentions:
        assert line.lstrip().startswith("#"), line


def test_the_documents_a_reader_opens_first_carry_both_names():
    readme = (REPO / "README.md").read_text(encoding="utf-8")
    notes = (REPO / "docs/RELEASE_NOTES.md").read_text(encoding="utf-8")
    for text in (readme, notes):
        assert multivac_rsi.PRODUCT_NAME in text
        assert multivac_rsi.RELEASE_NAME in text
        # and each states the relationship rather than leaving it to be guessed
        assert "multivac_rsi" in text
    assert "rsi-platform" not in readme.splitlines()[2]


def test_the_console_banner_shows_the_product_name():
    page = (REPO / "src/multivac_rsi/monitoring/static/index.html").read_text(encoding="utf-8")
    assert f"<title>{multivac_rsi.PRODUCT_NAME} Monitor</title>" in page
    assert multivac_rsi.PRODUCT_NAME in page.split("<header>")[1].split("</header>")[0]
