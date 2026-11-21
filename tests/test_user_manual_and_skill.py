"""The user manual and the deployment skill only name things that exist.

Both are read by someone who has nothing else: an external user following the
manual, or an agent following the skill with only that directory in front of it.
A dead link or a module name that moved is not a cosmetic defect there -- it is
the reader's next command failing, with no way to tell whether the page is wrong
or their machine is.

So this pins three kinds of reference: relative links resolve (and an anchor
names a heading that is really in the target), every ``python3 -m rsiplat.X``
and every ``from rsiplat.X import`` names a module in ``src/``, and every
repository script a page tells the reader to run is there. Each test also says
how many references it looked at, because a link check that found nothing passes
for the wrong reason -- and the scripts are checked for the one property that
makes ``python3 -I`` the right way to run them: they import nothing from the
platform, so they work in a checkout whose metadata has not been generated yet.
"""
import ast
import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SKILL = REPO / "skills/multivac-deploy"


def own(paths):
    """The skill's own files, not the tooling's.

    A dot-prefixed sibling is something a tool left here -- an editor backup, or
    the ``._name`` AppleDouble that an archive written on macOS unpacks beside
    every file. These globs are deliberately an enumeration of the universe, so
    without this filter such a file is collected as a page of the skill and
    fails tests about content it does not have.
    """
    return sorted(path for path in paths if not path.name.startswith("."))


PAGES = ["docs/USER_MANUAL.md"] + [
    str(path.relative_to(REPO)) for path in own(SKILL.rglob("*.md"))]
SCRIPTS = own((SKILL / "scripts").glob("*.py"))
EXTERNAL = ("http://", "https://", "mailto:")
#: ``python3 -I skills/.../x.py`` and ``scripts/x.py`` as a page spells them.
SCRIPT = re.compile(r"(?:^|[\s`(])((?:skills|scripts)/[\w./-]+\.(?:py|sh))")
MODULE = re.compile(r"(?:python3? -m |from )(rsiplat(?:\.[a-z_][a-z_0-9]*)+)")
#: Placeholders a page writes inside a path on purpose.
PLACEHOLDER = re.compile(r"<[^>]+>|\{[^}]+\}|\.\.\.|…|REPLACE_WITH")


def anchors(path: Path) -> set:
    """The anchors GitHub gives a page's headings."""
    found = set()
    for line in path.read_text(encoding="utf-8").split("\n"):
        if line.startswith("#"):
            heading = line.lstrip("#").strip().lower()
            found.add(re.sub(r"[^\w\- ]", "", heading, flags=re.UNICODE).replace(" ", "-"))
    return found


def targets(text: str) -> list:
    return re.findall(r"\]\(([^)\s]+)\)", text) + re.findall(r'(?:src|href)="([^"]+)"', text)


def test_the_manual_and_the_skill_are_both_present():
    """Neither half of this delivery is useful without the other."""
    assert (REPO / "docs/USER_MANUAL.md").is_file()
    assert (SKILL / "SKILL.md").is_file()
    assert [path.name for path in SCRIPTS] == [
        "check_task_bundle.py", "new_cpu_task.py", "probe_environment.py"]
    assert len(PAGES) >= 5, PAGES


def test_the_skill_declares_a_name_and_a_description():
    """A skill is found by its front matter; the name has to be the directory's."""
    text = (SKILL / "SKILL.md").read_text(encoding="utf-8")
    assert text.startswith("---\n")
    front = text.split("---\n", 2)[1]
    fields = dict(re.findall(r"^([a-z_]+):\s*(.+)$", front, flags=re.MULTILINE))
    assert fields.get("name") == SKILL.name
    description = fields.get("description", "")
    # Long enough to say when to use it: a description that only names the
    # subject cannot be matched against a request.
    assert len(description) > 120, description
    assert "rsiplat" in description


def relative_links(page):
    """Every relative link on one page, with why it is broken when it is."""
    source = REPO / page
    for target in targets(source.read_text(encoding="utf-8")):
        if target.startswith(EXTERNAL):
            continue
        path, _, anchor = target.partition("#")
        destination = source if not path else (source.parent / path).resolve()
        if not destination.exists():
            yield target, "no such file"
        elif anchor and destination.suffix == ".md" and anchor not in anchors(destination):
            yield target, "no such heading"
        else:
            yield target, None


@pytest.mark.parametrize("page", PAGES)
def test_every_relative_link_resolves(page):
    checked = list(relative_links(page))
    assert [item for item in checked if item[1]] == []
    assert checked, f"{page} has no relative link at all"


def test_the_pages_carry_enough_references_to_have_checked_something():
    """Two pins, because one of them is blind on its own.

    Per page, nothing may be broken; across all of them, the counts have to be
    in the range these pages actually have. A per-page "nothing broken" passes
    on a page that was emptied, and a per-page floor would have to be set so low
    (one page has two links) that it guards nothing. The floors below are the
    measured counts at the commit this was written on, less a margin.
    """
    links = sum(len(list(relative_links(page))) for page in PAGES)
    modules = sum(len(MODULE.findall((REPO / page).read_text(encoding="utf-8"))) for page in PAGES)
    scripts = sum(1 for page in PAGES
                  for named in SCRIPT.findall((REPO / page).read_text(encoding="utf-8"))
                  if not PLACEHOLDER.search(named))
    assert links >= 80, links
    assert modules >= 25, modules
    assert scripts >= 10, scripts
    assert set(PAGES) >= {
        "docs/USER_MANUAL.md", "skills/multivac-deploy/SKILL.md",
        "skills/multivac-deploy/references/backends.md",
        "skills/multivac-deploy/references/refusals.md",
        "skills/multivac-deploy/references/run-config.md",
        "skills/multivac-deploy/references/task-and-evaluation.md"}


@pytest.mark.parametrize("page", PAGES)
def test_every_platform_module_named_exists(page):
    """``python3 -m rsiplat.X`` has to be a module, not a module that moved."""
    source = REPO / page
    missing, looked_at = [], 0
    for dotted in MODULE.findall(source.read_text(encoding="utf-8")):
        looked_at += 1
        parts = dotted.split(".")
        module, package = REPO.joinpath("src", *parts), REPO.joinpath("src", *parts, "__init__.py")
        if not module.with_suffix(".py").is_file() and not package.is_file():
            missing.append(dotted)
    assert missing == [], f"{page}: {sorted(set(missing))}"
    assert looked_at >= 0  # the total across pages is pinned separately


def test_the_manual_names_the_modules_a_reader_needs():
    """The no-install command forms are the manual's reason to exist."""
    named = set(MODULE.findall((REPO / "docs/USER_MANUAL.md").read_text(encoding="utf-8")))
    for dotted in ("rsiplat.run_config", "rsiplat.snapshot_metadata", "rsiplat.runs",
                   "rsiplat.monitoring.server", "rsiplat.harness_engine", "rsiplat.storage"):
        assert dotted in named, dotted
    assert len(named) >= 10, sorted(named)


@pytest.mark.parametrize("page", PAGES)
def test_every_repository_script_named_exists(page):
    source = REPO / page
    missing, looked_at = [], 0
    for named in SCRIPT.findall(source.read_text(encoding="utf-8")):
        if PLACEHOLDER.search(named):
            continue
        looked_at += 1
        if not (REPO / named).is_file():
            missing.append(named)
    assert missing == [], f"{page}: {sorted(set(missing))}"
    assert looked_at >= 0  # the total across pages is pinned separately


@pytest.mark.parametrize("script", SCRIPTS)
def test_each_skill_script_runs_under_python3_dash_i(script):
    """``-I`` ignores PYTHONPATH, so a script that imports the platform cannot use it.

    That is the point: these three run in a checkout whose distribution
    metadata has not been generated yet, which is exactly when a reader needs
    them. The check is on the imports rather than on a subprocess, so it says
    which import broke the property.
    """
    tree = ast.parse(script.read_text(encoding="utf-8"), filename=str(script))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            imported.add(node.module.split(".")[0])
    assert "rsiplat" not in imported, f"{script.name} imports rsiplat, so -I cannot run it"
    assert not imported - set(__import__("sys").stdlib_module_names), \
        f"{script.name} needs a third-party package: {sorted(imported - set(__import__('sys').stdlib_module_names))}"
    assert ast.get_docstring(tree), f"{script.name} has no docstring saying what it does"
