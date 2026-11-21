"""The pages a newcomer opens first do not point at things that are not there.

The README is the product's front page, and on 2026-11-21 most of its length
moved into pages of their own (the technical overview, the task tables, the
news, the contributing guide, the full documentation index). A move like that
is exactly when links rot: a path that was right from the repository root is
wrong from ``docs/``, and an anchor names a heading that now lives in another
file. Nothing checked this before -- the repository-wide reference check was
never installed -- so this checks the front page and the pages it was split
into, and says how many links it looked at so a pass cannot come from having
found none.
"""
import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
PAGES = ("README.md", "CONTRIBUTING.md", "docs/README.md", "docs/TECHNICAL_OVERVIEW.md",
         "docs/SUPPORTED_TASKS.md", "docs/NEWS.md")
EXTERNAL = ("http://", "https://", "mailto:")


def _anchors(path: Path) -> set:
    """The anchors GitHub gives a page's headings: lower-case, punctuation dropped, spaces to hyphens."""
    found = set()
    for line in path.read_text(encoding="utf-8").split("\n"):
        if line.startswith("#"):
            heading = line.lstrip("#").strip().lower()
            found.add(re.sub(r"[^\w\- ]", "", heading, flags=re.UNICODE).replace(" ", "-"))
    return found


def _targets(text: str) -> list:
    return re.findall(r"\]\(([^)\s]+)\)", text) + re.findall(r'(?:src|href)="([^"]+)"', text)


@pytest.mark.parametrize("page", PAGES)
def test_every_relative_link_on_a_front_page_resolves(page):
    source = REPO / page
    broken, looked_at = [], 0
    for target in _targets(source.read_text(encoding="utf-8")):
        if target.startswith(EXTERNAL):
            continue
        looked_at += 1
        path, _, anchor = target.partition("#")
        destination = source if not path else (source.parent / path).resolve()
        if not destination.exists():
            broken.append((target, "no such file"))
        elif anchor and destination.suffix == ".md" and anchor not in _anchors(destination):
            broken.append((target, "no such heading"))
    assert looked_at >= 5, f"{page}: only {looked_at} links found, so this checked almost nothing"
    assert broken == []


def test_the_readme_stays_a_front_page():
    """What moved out stays out: the README is the short version, and the long one is linked from it."""
    readme = (REPO / "README.md").read_text(encoding="utf-8")
    assert len(readme.split("\n")) < 320, "the README has grown back past a front page; move detail into docs/"
    for page in ("docs/TECHNICAL_OVERVIEW.md", "docs/SUPPORTED_TASKS.md", "docs/NEWS.md", "CONTRIBUTING.md",
                 "docs/README.md", "docs/RELEASE_NOTES.md", "docs/KNOWN_ISSUES.md"):
        assert f"]({page}" in readme, f"the README no longer links {page}"
    for figure in ("hero", "config", "gate", "loop", "generations", "layers"):
        assert f"docs/assets/readme/{figure}.svg" in readme
