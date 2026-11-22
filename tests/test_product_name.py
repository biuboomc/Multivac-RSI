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
import re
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


def test_the_console_banner_shows_the_product_name():
    page = (REPO / "src/multivac_rsi/monitoring/static/index.html").read_text(encoding="utf-8")
    assert f"<title>{multivac_rsi.PRODUCT_NAME} Monitor</title>" in page
    assert multivac_rsi.PRODUCT_NAME in page.split("<header>")[1].split("</header>")[0]


#: What this product called itself before. The package's own earlier name is a different
#: string, and ``tests/test_one_cut_rename.py`` holds that one everywhere; this is the
#: product's, which that test cannot see -- it is not the same spelling.
OLDER_PRODUCT_NAME = "rsi-platform"


def self_descriptions() -> dict:
    """What this product calls itself wherever somebody outside the repository reads it.

    Each one is found by content, not by position. The line this used to read -- the
    README's third -- stopped being the tagline when the hero block moved, and the
    assertion went on passing over ``</p>``: a pin that cannot say what it is looking at
    is idle long before anyone notices. The hero's alt text is the sentence a reader (or
    a screen reader) meets first, so it is taken by its attribute.
    """
    readme = (REPO / "README.md").read_text(encoding="utf-8")
    pyproject = (REPO / "pyproject.toml").read_text(encoding="utf-8")
    dockerfile = (REPO / "docker/agent-runner/Dockerfile").read_text(encoding="utf-8")
    hero = re.search(r'<img [^>]*\balt="([^"]*)"', readme)
    described = re.search(r'^description = "(.*)"$', pyproject, re.M)
    labelled = re.search(r'^LABEL org\.opencontainers\.image\.description="(.*)"$', dockerfile, re.M)
    assert hero, "the README opens with no image carrying alt text"
    assert described, "pyproject declares no description for the distribution"
    assert labelled, "the agent-runner image no longer labels its own description"
    return {
        "README.md": hero.group(1),
        "pyproject.toml": described.group(1),
        "docker/agent-runner/Dockerfile": labelled.group(1),
    }


def test_every_place_the_product_describes_itself_names_it_the_one_way():
    """One declaration, and every self-description follows it -- all of them, not one.

    The README's tagline was pinned on its own, and the agent-runner image's description
    drifted for exactly that reason: it is baked into the image, ``docker inspect`` prints
    it to anyone who pulls, and nothing compared it with ``PRODUCT_NAME``. A pin narrower
    than the claim it stands for is how that happens, so the places are enumerated here and
    counted: a new one is an answer in this list instead of a gap nobody sees.
    """
    descriptions = self_descriptions()
    for where, text in sorted(descriptions.items()):
        assert multivac_rsi.PRODUCT_NAME in text, (
            "%s describes the product without naming it: %r" % (where, text))
        assert OLDER_PRODUCT_NAME not in text, (
            "%s still calls the product %r: %r" % (where, OLDER_PRODUCT_NAME, text))
    assert len(descriptions) == 3, "self-descriptions compared: %s" % sorted(descriptions)
