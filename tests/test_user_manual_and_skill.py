"""The user manual and the deployment skill only name things that exist.

Both are read by someone who has nothing else: an external user following the
manual, or an agent following the skill with only that directory in front of it.
A dead link or a module name that moved is not a cosmetic defect there -- it is
the reader's next command failing, with no way to tell whether the page is wrong
or their machine is.

So this pins five kinds of reference: relative links resolve (and an anchor
names a heading that is really in the target), every ``python3 -m multivac_rsi.X``
and every ``from multivac_rsi.X import`` names a module in ``src/``, every
repository script a page tells the reader to run is there, every flag a command
line passes is declared by the module ``-m`` runs, and every refusal the
pages quote is still raised by the tree they attribute it to -- for the one a
reader is told to expect from a command, by running that command and comparing
what it printed and the status it exited with. Each test also says
how many references it looked at, because a link check that found nothing passes
for the wrong reason -- and the scripts are checked for the one property that
makes ``python3 -I`` the right way to run them: they import nothing from the
platform, so they work in a checkout whose metadata has not been generated yet.

One guard here is not a reference but a prohibition, and it reads every tracked
page rather than these six: a claim the release notes retracted must not still
stand somewhere else in the repository, which is where it was found standing.
"""
import ast
import functools
import importlib.util
import json
import re
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SKILL = REPO / "skills/multivac-deploy"
#: The three trees a refusal can come from. A message raised by an evaluation
#: plugin is not in ``src/``, and a page that reads as if it were sends the
#: reader grepping the wrong tree -- which looks exactly like an invented
#: message.
#: ``skills`` is here because the pages also quote the output of their own
#: generator, and that string drifts as easily as a platform message.
TREES = {"src": REPO / "src", "plugins": REPO / "plugins", "scripts": REPO / "scripts",
         "skills": SKILL / "scripts"}
#: ``(stem, tree)`` for every refusal the pages quote: the longest run of fixed
#: words in the message, short enough not to cross a line break in the source,
#: and the tree it must come from. Each stem is also required *not* to be in
#: ``src/`` when the tree is not ``src`` -- that is what makes the page's
#: provenance label a claim rather than a decoration. Without this table the
#: quotes are copies with nothing holding them: a reviewer rewrote one of these
#: messages in the source and the whole suite stayed green.
REFUSALS = (
    # The variable name and "required by <what>" are formatted in at run
    # time, so only the tail of this one is fixed text.
    ("the run would fail when that code first reads it", "src"),
    ("needs the site profile", "src"),
    ("could not clear an instance", "plugins"),
    ("no site profile for this machine", "scripts"),
    ("still carries the unbound site placeholder", "src"),
    ("task package path not found", "src"),
    ("task setup requires compute_worker transport", "src"),
    ("gate address is not dialable from the container", "src"),
    ("compute backend has no Host shared mount capability", "src"),
    ("evaluation workspace must be a separate direct run child", "src"),
    ("must not contain host-only marker", "src"),
    ("known open-source adapters", "src"),
    ("plugin selection requires exactly one", "src"),
    ("runs root not found", "src"),
    ("exceeds the platform ceiling of", "src"),
    ("instances must belong to exactly one split", "plugins"),
    ("requires protected offline execution", "plugins"),
    ("a checker-only file survived the solver view of", "plugins"),
    ("a prompt file is declared checker_only", "plugins"),
    ("checker_only lists instance-relative globs", "plugins"),
    ("runs volume has", "scripts"),
    ("the controller environment lacks", "src"),
    ("checks pass; the controller refuses to start", "skills"),
    ("contain a symlink, and an instance may not", "skills"),
    ("source data must not contain links:", "plugins"),
    ("prints the inferred calls alone", "src"),
)
#: Rows of the refusals table that quote something no tree of ours raises, with
#: why. The enumeration test below allows exactly these and nothing more, so a
#: new quoted message has to be pinned in ``REFUSALS`` or excused here.
NOT_OURS = {
    "mkdir: cannot create directory": "coreutils inside the unit, not our text",
    "resource_limit": "a rejection code, not a message",
    "python -m multivac_rsi.activity: error: not a directory": "argparse's own wording",
    "RSI_DSH_FILE_TOOLS": "a variable to set, not a refusal",
    "score: objective": "a configuration combination nothing refuses -- that is the row",
    # Quoted as shapes to recognise. The cluster scheduler says these, the platform
    # only waits for them, so there is nothing in any tree of ours to pin them to.
    # The node counts are written as <N> because a real one names the cluster's
    # size; the request figures in the quota line (`cpu : 2/0`) are kept, because
    # what that line teaches is how to read "asked for 2, have 0".
    "insufficient group quota": "the cluster scheduler's words, not ours",
    "nodes are unavailable": "the cluster scheduler's words, not ours",
}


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
MODULE = re.compile(r"(?:python3? -m |from )(multivac_rsi(?:\.[a-z_][a-z_0-9]*)+)")
#: Placeholders a page writes inside a path on purpose.
PLACEHOLDER = re.compile(r"<[^>]+>|\{[^}]+\}|\.\.\.|…|REPLACE_WITH")
#: ``python3 -m multivac_rsi.X ...`` as a page spells it: the module, and the rest of
#: that command line, which is where its flags are.
COMMAND = re.compile(r"python3? -m (multivac_rsi(?:\.[a-z_][a-z_0-9]*)+)([^\n`]*)")
#: A long flag as a command line passes it.
FLAG = re.compile(r"(?<![\w-])--[a-z][a-z0-9-]*")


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
    assert "multivac_rsi" in description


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
    """``python3 -m multivac_rsi.X`` has to be a module, not a module that moved."""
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
    for dotted in ("multivac_rsi.run_config", "multivac_rsi.snapshot_metadata", "multivac_rsi.runs",
                   "multivac_rsi.monitoring.server", "multivac_rsi.harness_engine", "multivac_rsi.storage"):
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


@functools.lru_cache(maxsize=None)
def tree_text(name):
    """Every Python source line in one tree, lowercased, as one string."""
    return "\n".join(path.read_text(encoding="utf-8", errors="replace")
                     for path in sorted(TREES[name].rglob("*.py"))
                     if "__pycache__" not in path.parts).lower()


@pytest.mark.parametrize("stem,tree", REFUSALS)
def test_each_quoted_refusal_is_still_in_the_tree_the_pages_name(stem, tree):
    """The quotes are copies; this is the only thing that keeps them true.

    Two assertions per message, because the second is the one with content: the
    stem has to be in the tree the pages say it comes from, and a message the
    pages attribute to a plugin or to a repository script must *not* also be in
    ``src/``. Attribution with nothing checking it drifts the moment a message
    moves.
    """
    assert stem.lower() in tree_text(tree), f"{stem!r} is no longer in {tree}/"
    # What this cannot pin, said here so nobody reads it as more: that the
    # refusal can actually happen. ``a checker-only file survived the solver
    # view of`` is in plugins/, so this test is green, and a review measured 99
    # layout and glob combinations without the plugin ever raising it. A string
    # being where a page says it is, is all this checks.
    if tree != "src":
        assert stem.lower() not in tree_text("src"), \
            f"{stem!r} is now in src/ too; the pages call it {tree}/-only"


def quoted_refusal_rows():
    """Rows of the refusals table whose first cell quotes a literal message."""
    text = (SKILL / "references/refusals.md").read_text(encoding="utf-8")
    for line in text.split("\n"):
        if not line.startswith("| `"):
            continue
        quoted = re.findall(r"`([^`]+)`", line.split("|")[1])
        if quoted and len(quoted[0].split()) >= 2:
            yield quoted[0]


#: A quote is message-shaped when it reads like a sentence the platform printed:
#: five words or more, four of them plain words, no table pipe, and starting
#: with a character rather than punctuation. Formulas (``min(p, (objective -
#: reference) / s)``) and flag strings fail all three of the last tests, which
#: is why the discriminator is positive rather than a list of exclusions.
def prose(page):
    """One page with its fenced code blocks removed and its line wrapping undone.

    Both steps are needed to see a quote at all: a fenced block would become
    one enormous span, and a quote in prose wraps across lines like any other
    text -- which an earlier version of this did not account for, so deleting a
    wrapped quote from the manual left the count unchanged and the guard green.
    """
    text = re.sub(r"```.*?```", "", (REPO / page).read_text(encoding="utf-8"), flags=re.DOTALL)
    return re.sub(r"\s*\n\s*", " ", text)


def quoted_messages():
    """Every message-shaped quote on every page, as (page, fragment)."""
    for page in PAGES:
        for fragment in re.findall(r"`([^`\n]+)`", prose(page)):
            words = fragment.split()
            plain = [word for word in words if word.isalpha() and len(word) >= 3]
            if (len(words) >= 5 and len(plain) >= 4 and "|" not in fragment
                    and fragment[:1].isalnum()):
                yield page, fragment


def test_every_message_shaped_quote_on_every_page_is_pinned_or_excused():
    """The universe is all six pages, not just the refusals table.

    The table was the first place quotes were pinned, and pinning only it left
    the manual and SKILL.md free to quote anything. So every message-shaped
    quote on any page has to be covered by a stem in ``REFUSALS`` or named in
    ``NOT_OURS`` with a reason. The count is pinned too, because a
    discriminator that stopped matching would otherwise pass with nothing to
    check. Measured at the commit this was written on: 28 quotes on 4 of the 6
    pages (the floor below leaves a margin of 8, not of 28).
    """
    found = list(quoted_messages())
    unpinned = sorted({fragment for _, fragment in found
                       if not any(stem.lower() in fragment.lower() for stem, _ in REFUSALS)
                       and not any(excused in fragment for excused in NOT_OURS)})
    assert unpinned == [], ("these quotes read as platform messages and nothing checks them; add a"
                            " stem to REFUSALS or a reason to NOT_OURS: %r" % unpinned)
    # Exact, not a floor with room: at a floor of 20 a reviewer deleted five
    # quotes and this still passed. Raise it deliberately when a page gains one.
    # Occurrences, not distinct quotes: 43 on 4 pages when this was written, 28
    # before the line-unwrapping above (which is what a wrapped-quote blind spot
    # cost), 44 at the baseline this batch started from, and 46 now -- the one
    # refusal added here is quoted twice, in the manual and in the table.
    assert len(found) >= 46, ("quotes that used to reach this guard no longer do (%d of 46). If a"
                              " page really lost one, lower this on purpose." % len(found))


def test_every_quoted_refusal_row_is_pinned_or_excused():
    """The same, narrowed to the refusals table, where a row is the unit.

    A row can quote a message the discriminator above does not read as one --
    ``checker_only entries are instance-relative globs: <pattern>`` has two
    plain words in it -- so the table is enumerated by rows as well. The last
    assertion is a floor, and it is there for the case the two enumerations
    cannot see: a table emptied of its rows would satisfy "nothing unpinned".
    """
    rows = list(quoted_refusal_rows())
    unpinned = [row for row in rows
                if not any(stem.lower() in row.lower() for stem, _ in REFUSALS)
                and not any(excused in row for excused in NOT_OURS)]
    assert unpinned == [], ("these refusal rows quote a message nothing checks; add a stem to"
                           " REFUSALS or a reason to NOT_OURS: %r" % unpinned)
    # Also exact. ``len(REFUSALS) - 2`` left five rows' worth of slack, which a
    # reviewer walked straight through.
    assert len(rows) >= 26, ("the refusals table lost a row that quotes a message (%d of 26);"
                             " lower this on purpose if that was the intent" % len(rows))


def test_the_scripts_credential_words_match_the_platforms():
    """A copy of a list in a file that may not import it needs something to hold it.

    ``check_task_bundle.py`` keeps the environment-variable word lists as
    literals, because importing ``multivac_rsi.redaction`` would cost it
    ``python3 -I`` and so cost a reader the one checkout where the script
    matters most. A test can import both and compare, which is the only reason
    the copy is allowed: the first version of it was missing ``secrets`` and
    ``passwords``, so ``MY_SECRETS`` was handed to the bundle's own programs.
    """
    from multivac_rsi.redaction import CREDENTIAL_WORDS, GLUED_WORDS

    source = (SKILL / "scripts/check_task_bundle.py").read_text(encoding="utf-8")
    namespace = {}
    for line in ("REDACT_ENV", "REDACT_ENV_GLUED"):
        start = source.index(line + " = ")
        end = source.index(")", start) + 1
        exec(compile(source[start:end], "<lists>", "exec"), namespace)  # noqa: S102
    assert set(namespace["REDACT_ENV"]) == set(CREDENTIAL_WORDS)
    assert set(namespace["REDACT_ENV_GLUED"]) == set(GLUED_WORDS)
    # The property both lists exist for, stated as cases rather than as words.
    for name in ("RSI_DRIVER_KEY", "PGPASSWORD", "MY_SECRETS", "db-passwords", "x.api.token"):
        parts = [part for part in name.replace("-", "_").replace(".", "_").lower().split("_") if part]
        assert parts[-1] in namespace["REDACT_ENV"] or parts[-1].endswith(namespace["REDACT_ENV_GLUED"]), name
    for name in ("PWD", "OLDPWD", "PATH", "HOME", "API_KEYS"):
        parts = [part for part in name.replace("-", "_").replace(".", "_").lower().split("_") if part]
        assert not (parts[-1] in namespace["REDACT_ENV"]
                    or parts[-1].endswith(namespace["REDACT_ENV_GLUED"])), name


def load_check_script():
    """Import ``check_task_bundle.py`` by path, which nothing else does.

    It is a script a reader runs with ``python3 -I``, not a module of the
    package; importing it here is only so two of its functions can be put
    against a real directory layout.
    """
    spec = importlib.util.spec_from_file_location(
        "check_task_bundle_under_test", SKILL / "scripts/check_task_bundle.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_a_checker_only_glob_that_misses_one_depth_is_reported(tmp_path):
    """The layout nothing in the chain used to report.

    ``checker_only: ["answer.json"]`` with a ``nested/answer.json`` beside it.
    The staged copy keeps the nested one; the plugin's post-copy re-check
    applies the same predicate that dropped the top-level one, so it finds
    nothing; and the script's own report used to sit in the ``elif`` arm of
    "nothing declared", so a declaration that looked right silenced it. The
    second half of this test is the proof of the first: the view really does
    still hold the file that the survivor predicate cannot see.
    """
    script = load_check_script()
    instance = tmp_path / "dev-1"
    (instance / "nested").mkdir(parents=True)
    for relative in ("items.json", "answer.json", "nested/answer.json"):
        (instance / relative).write_text("{}", encoding="utf-8")

    assert script.what_stays_visible(instance, []) == ["answer.json", "nested/answer.json"]
    assert script.what_stays_visible(instance, ["answer.json"]) == ["nested/answer.json"]
    assert script.what_stays_visible(instance, ["**/answer.json"]) == ["answer.json"]
    assert script.what_stays_visible(instance, ["answer.json", "**/answer.json"]) == []

    view, hidden = script.solver_view(instance, ["answer.json"], tmp_path / "view")
    assert hidden == ["answer.json"]
    assert (view / "nested" / "answer.json").is_file(), "the candidate side can still read it"
    assert script.matching(view, ["answer.json"]) == [], \
        "the survivor predicate finds nothing, which is why it is not a guard"


def minimal_bundle(tmp_path, globs, link=False):
    """The smallest configuration the check will read, with an answer at two depths."""
    source = tmp_path / "source"
    (source / "instances" / "dev-1" / "nested").mkdir(parents=True)
    for relative in ("items.json", "answer.json", "nested/answer.json"):
        (source / "instances" / "dev-1" / relative).write_text("{}", encoding="utf-8")
    if link:
        (source / "instances" / "dev-1" / "link").symlink_to(
            source / "instances" / "dev-1" / "nested", target_is_directory=True)
    (source / "checker").mkdir()
    (source / "references.json").write_text(json.dumps({"dev-1": 1.0}), encoding="utf-8")
    (tmp_path / "package" / "baseline").mkdir(parents=True)
    options = {"source": "data", "splits": {"dev": ["dev-1"]},
               "metric": {"id": "m", "score": "relative_gap", "objective": "minimize",
                          "infeasible_score": 10},
               "solver": {"argv": ["true"], "output": "out.json", "time_limit_s": 5},
               "checker": {"argv": ["true"]}}
    if globs is not None:
        options["checker_only"] = globs
    config = tmp_path / "run_config.json"
    config.write_text(json.dumps({
        "package": str(tmp_path / "package"),
        "task_setup": {"options": {"sources": {"data": {"path": str(source)}},
                                   "evaluation": {"options": options}}}}), encoding="utf-8")
    return config


@pytest.mark.parametrize("globs", [None, [], ["answer.json"], ["**/answer.json"]])
def test_an_answer_the_candidate_can_still_read_reaches_the_output(tmp_path, capsys, globs):
    """The call site, not the function -- which is the whole point of this one.

    The first version of the fix passed its own unit test with the call site
    mutated back to "only scan when no globs are declared": the function was
    tested, the wiring was not. So this runs ``main`` on a bundle with
    ``answer.json`` *and* ``nested/answer.json`` and reads the printed report.
    Every glob set here leaves one of the two readable -- ``**/answer.json``
    needs a slash in the path, so on its own it lets the top-level file
    through -- and each has to be reported.
    """
    script = load_check_script()
    code = script.main([str(minimal_bundle(tmp_path, globs)), "--no-run"])
    printed = json.loads(capsys.readouterr().out)
    assert code == 1
    assert [problem for problem in printed["problems"]
            if "reads like a per-instance answer" in problem], printed["problems"]


def test_the_reviewers_symlink_shape_is_refused_and_why(tmp_path, capsys):
    """The exact layout a review built, and the two facts that make it a refusal.

    ``real/answer.json`` with ``link -> real`` and
    ``checker_only: ["real/answer.json"]``: the glob hides the answer from the
    copy and the copy delivers it anyway as ``link/answer.json``, because
    ``copytree`` walks a directory symlink and ``rglob`` does not descend it.
    So the scan that is otherwise equal to scanning the copy reports nothing
    (first assertion), the copy really does hold the file (second), and the
    bundle is refused with the link named (third). Measured on the host's
    Python 3.10 before any of this was written.
    """
    script = load_check_script()
    instance = tmp_path / "dev-1"
    (instance / "real").mkdir(parents=True)
    (instance / "problem.json").write_text("{}", encoding="utf-8")
    (instance / "real" / "answer.json").write_text("{}", encoding="utf-8")
    (instance / "link").symlink_to(instance / "real", target_is_directory=True)

    assert script.what_stays_visible(instance, ["real/answer.json"]) == []
    view, hidden = script.solver_view(instance, ["real/answer.json"], tmp_path / "view")
    assert (view / "link" / "answer.json").is_file(), "delivered by the path the scan cannot see"
    assert not (view / "real" / "answer.json").exists(), "and hidden by the path it can"

    found = dict(script.symlink_problems(instance, ["real/answer.json"]))
    assert list(found) == ["link"], found
    assert "directory" in found["link"]


@pytest.mark.parametrize("shape,reason", [
    ("dir", "directory"),
    ("hidden", "checker_only"),
    ("outside", "out of the instance"),
    ("broken", "nothing that exists"),
    ("plain", "second readable path"),
])
def test_every_symlink_shape_is_refused_with_its_own_reason(tmp_path, shape, reason):
    """Five shapes, five reasons, because "a link" is not one failure.

    Each was measured against ``shutil.copytree(symlinks=False)`` on the host:
    the directory link delivers unseen paths, a link to a hidden file carries
    its bytes past the glob, a link out carries a foreign file's bytes in, a
    broken link makes the Host's own copy raise, and a plain one is a duplicate
    path with nothing to recommend it. A single "contains a link" message would
    pass this test while telling a reader none of that.
    """
    script = load_check_script()
    instance = tmp_path / "dev-1"
    (instance / "real").mkdir(parents=True)
    (instance / "real" / "answer.json").write_text("{}", encoding="utf-8")
    (instance / "problem.json").write_text("{}", encoding="utf-8")
    (tmp_path / "outside.json").write_text("{}", encoding="utf-8")
    links = {"dir": (instance / "link", instance / "real"),
             "hidden": (instance / "copy.json", instance / "real" / "answer.json"),
             "outside": (instance / "elsewhere.json", tmp_path / "outside.json"),
             "broken": (instance / "gone.json", instance / "not-there.json"),
             "plain": (instance / "also.json", instance / "problem.json")}
    link, target = links[shape]
    link.symlink_to(target)

    found = dict(script.symlink_problems(instance, ["real/answer.json"]))
    assert list(found) == [link.name], found
    assert reason in found[link.name], found


#: For each reason ``symlink_problems`` can give, a phrase a page has to carry.
#: Not the reason's own text -- a page says it in prose, not in the script's
#: words -- but something specific enough that the phrase cannot be there by
#: accident. A review found all five reasons pinned in code and the fifth
#: described on no page at all, so a reader could get a refusal that nothing
#: written down explained.
SYMLINK_REASON_ON_A_PAGE = {
    "directory": "paths no",
    "hidden": "past the glob",
    "outside": "bytes in",
    "broken": "copy raise",
    "plain": "second readable path",
}


@pytest.mark.parametrize("key", sorted(SYMLINK_REASON_ON_A_PAGE))
def test_every_symlink_reason_is_described_for_both_readers(key):
    """Each reason has to be findable by both readers, not by one of them.

    The manual is read by a person and the skill by an agent, and they are
    delivered together for that reason, so "some page says it" is the wrong
    bar: deleting the sentence from the manual while the skill keeps it leaves
    half the audience with an unexplained refusal. Measured by mutation --
    with "some page" it passed.
    """
    phrase = SYMLINK_REASON_ON_A_PAGE[key].lower()
    manual = phrase in prose("docs/USER_MANUAL.md").lower()
    skill = [page for page in PAGES
             if page.startswith("skills/") and phrase in prose(page).lower()]
    assert manual, f"docs/USER_MANUAL.md says nothing like {phrase!r} for {key!r}"
    assert skill, f"no page of the skill says anything like {phrase!r} for {key!r}"


def test_a_symlink_branch_can_only_name_a_reason_in_the_table():
    """The branch → table → page chain, pinned at its first link.

    A review measured the gap this closes: the table was checked against the
    pages and the **branches** were not, so a sixth branch carrying its own
    sentence satisfied every guard here and appeared on no page -- the original
    defect with one more layer. So this reads the function's own source: every
    string constant it appends must be a key of ``SYMLINK_REASONS``, and every
    key must be appended by some branch, because a reason the pages describe
    and nothing can emit is the same bookkeeping error the other way round.
    """
    tree = ast.parse((SKILL / "scripts/check_task_bundle.py").read_text(encoding="utf-8"))
    function = next((node for node in ast.walk(tree)
                     if isinstance(node, ast.FunctionDef)
                     and node.name == "symlink_problems"), None)
    assert function is not None, (
        "check_task_bundle.py no longer defines symlink_problems: renamed or gone, and a bare"
        " next() here would have raised StopIteration, which reads as this test being broken"
        " rather than as the branch-to-table chain it checks having come apart")
    named = set()
    for node in ast.walk(function):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr == "append" and node.args):
            for element in getattr(node.args[0], "elts", []):
                if isinstance(element, ast.Constant) and isinstance(element.value, str):
                    named.add(element.value)
    script = load_check_script()
    assert named, "no branch names a reason; this test has stopped reading anything"
    assert named == set(script.SYMLINK_REASONS), (
        "the branches and the reason table have diverged: %r"
        % (named ^ set(script.SYMLINK_REASONS),))


def test_the_set_of_symlink_reasons_is_the_set_the_pages_cover():
    """The other pin: the universe of reasons, not only the ones listed here.

    Without this, adding a sixth reason to the script passes every test above
    while no page mentions it -- which is exactly how the fifth got shipped
    undescribed.
    """
    script = load_check_script()
    assert set(script.SYMLINK_REASONS) == set(SYMLINK_REASON_ON_A_PAGE), (
        "symlink reasons and the phrases pages must carry for them have diverged: %r"
        % (set(script.SYMLINK_REASONS) ^ set(SYMLINK_REASON_ON_A_PAGE),))


def test_an_instance_without_links_is_not_complained_about(tmp_path):
    """The other side, so the check above is not "always refuse"."""
    script = load_check_script()
    instance = tmp_path / "dev-1"
    (instance / "real").mkdir(parents=True)
    for relative in ("problem.json", "real/answer.json"):
        (instance / relative).write_text("{}", encoding="utf-8")
    assert script.symlink_problems(instance, ["real/answer.json"]) == []


def test_the_symlink_refusal_reaches_the_output(tmp_path, capsys):
    """The wiring, not the function -- the mistake this file made one batch ago.

    ``symlink_problems`` has its own tests; this one checks that what it finds
    reaches ``problems`` and the exit status, on a bundle read end to end.
    """
    script = load_check_script()
    # The globs cover the top-level answer and miss the nested one, so the
    # answer scan *would* report something here if it ran. That is what makes
    # the assertion below a measurement: with the instance skipped there is no
    # exposure problem, and without the skip there is one. With globs covering
    # both depths this test passed either way -- found by mutation.
    config = minimal_bundle(tmp_path, ["answer.json"], link=True)
    code = script.main([str(config), "--no-run"])
    printed = json.loads(capsys.readouterr().out)
    assert code == 1
    assert [problem for problem in printed["problems"]
            if "contain a symlink" in problem], printed["problems"]
    assert printed["symlinks"] == {"dev-1": {"link": printed["symlinks"]["dev-1"]["link"]}}
    assert "directory" in printed["symlinks"]["dev-1"]["link"]
    # And the receipt must not answer the question it cannot answer: a review
    # found `symlinks: {dev-1: …}` printed beside `exposed: {}` while the copy
    # really did hold link/answer.json.
    assert printed["unscanned"] == ["dev-1"]
    assert not [problem for problem in printed["problems"]
                if "reads like a per-instance answer" in problem], printed["problems"]
    # And the person reading `problems` has to be told that, not only the
    # program reading `unscanned`: otherwise they fix the links, run again, and
    # meet a second refusal they were never warned about.
    assert [problem for problem in printed["problems"]
            if "not scanned for readable answers" in problem], printed["problems"]


def test_patterning_the_answer_at_both_depths_clears_it(tmp_path, capsys):
    """And the other direction, so the test above is not passing on something else."""
    script = load_check_script()
    config = minimal_bundle(tmp_path, ["answer.json", "**/answer.json"])
    code = script.main([str(config), "--no-run"])
    printed = json.loads(capsys.readouterr().out)
    assert (code, printed["problems"]) == (0, [])
    assert printed["checker_only"] == ["answer.json", "**/answer.json"]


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
    assert "multivac_rsi" not in imported, f"{script.name} imports multivac_rsi, so -I cannot run it"
    assert not imported - set(__import__("sys").stdlib_module_names), \
        f"{script.name} needs a third-party package: {sorted(imported - set(__import__('sys').stdlib_module_names))}"
    assert ast.get_docstring(tree), f"{script.name} has no docstring saying what it does"


def entry_file(dotted):
    """The file ``python3 -m <dotted>`` runs: a package's ``__main__.py``, else the module itself."""
    parts = dotted.split(".")
    package = REPO.joinpath("src", *parts, "__main__.py")
    module = REPO.joinpath("src", *parts).with_suffix(".py")
    if package.is_file():
        return package
    return module if module.is_file() else None


def declared_flags(path):
    """The long flags one entry file declares to argparse, read from its own source.

    Literal first arguments of ``add_argument`` calls, not words in the file.
    The first version of this asked whether the flag's text appeared anywhere in
    the file, and a mutation renaming ``--no-inferred`` in the parser left every
    test green, because the module's own docstring still spelled the old name.
    All five entry files these pages name declare their flags as literals; one
    that builds them some other way declares none, which the tests below treat
    as a hole rather than a pass.
    """
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    found = set()
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr == "add_argument"):
            found.update(argument.value for argument in node.args
                         if isinstance(argument, ast.Constant)
                         and isinstance(argument.value, str)
                         and argument.value.startswith("--"))
    return found


def flag_claims_in(text):
    """``(module, flags)`` for every command line in one page's text that passes a flag.

    Two deliberate steps, each measured on what these pages really carry. A
    line that ends in a backslash is joined with the next one first, because one
    of the manual's commands carries two of its flags there and a one-line
    reader skipped that line in silence. And a match whose rest begins with a
    colon is dropped: the pages also quote ``python -m multivac_rsi.activity: error:
    --inferred ...``, which is a refusal and not a command line, and reading it
    as one took four flags out of a message and counted them as something a
    reader was told to pass.
    """
    text = re.sub(r"\\\n\s*", " ", text)
    for dotted, rest in COMMAND.findall(text):
        if rest.startswith(":"):
            continue
        named = tuple(FLAG.findall(rest.split("#")[0]))
        if named:
            yield dotted, named


def flag_command_lines(page=None):
    """``(page, module, flags)`` across the pages, or one of them."""
    for name in PAGES if page is None else [page]:
        for dotted, named in flag_claims_in((REPO / name).read_text(encoding="utf-8")):
            yield name, dotted, named


def test_what_the_extractor_reads_and_what_it_refuses_to_read():
    """The two shapes these pages carry, so the two rules above are measurements.

    Neither rule is hypothetical: the manual has one command whose flags
    continue after a backslash, and the manual and the refusals table both
    quote a refusal that begins with the same words a command line does.
    """
    assert list(flag_claims_in("python3 -m multivac_rsi.monitoring.server --config x.json \\\n"
                               "    --runs-root <runs_root> --port 8766\n")) == [
        ("multivac_rsi.monitoring.server", ("--config", "--runs-root", "--port"))]
    assert list(flag_claims_in(
        "`python -m multivac_rsi.activity: error: --inferred prints the inferred calls alone;"
        " not with --rows, --survey or --no-inferred`")) == []
    assert list(flag_claims_in("python3 -m multivac_rsi.activity --rows --kind tool <run directory>")) == [
        ("multivac_rsi.activity", ("--rows", "--kind"))]


@pytest.mark.parametrize("page", PAGES)
def test_every_flag_a_command_line_passes_is_in_the_module_that_runs_it(page):
    """A renamed flag leaves the page telling the reader to pass something gone.

    The other four kinds of reference were pinned and this one was not, so
    ``--inferred``, ``--show-output`` or ``--runs-root`` could be renamed in a
    module's parser while every page kept naming the old one. What this cannot
    check is the other half of a flag: that it still does what the page says it
    does.
    """
    missing, unchecked = [], []
    for _page, dotted, named in flag_command_lines(page):
        source = entry_file(dotted)
        declared = declared_flags(source) if source is not None else set()
        if not declared:
            unchecked.append(dotted)
            continue
        missing.extend((dotted, flag) for flag in named if flag not in declared)
    assert missing == [], f"{page}: {sorted(set(missing))}"
    # Two ways this can read nothing and still pass: no entry file for the
    # module, and an entry file that declares no flag this can see. Both are
    # holes, because every flag on that line goes uncompared.
    assert unchecked == [], f"{page}: nothing to check {sorted(set(unchecked))} against"


def test_the_flags_checked_are_every_one_the_pages_pass():
    """The universe, because "nothing missing" is also what reading nothing gives.

    Measured at the commit this was written on: 16 command lines carrying 23
    flags, in five modules. The counts are floors to raise deliberately; the
    set of modules is exact, because a page that stops naming one of these is a
    change worth stopping on. What a floor cannot see is the other direction --
    an extractor that starts reading more than command lines -- which is what
    the test above measures instead.
    """
    found = list(flag_command_lines())
    flags = sum(len(named) for _page, _dotted, named in found)
    assert len(found) >= 16, ("command lines carrying a flag: %d of 16. Lower this on purpose if a"
                              " page really dropped one." % len(found))
    assert flags >= 23, ("flags compared: %d of 23. Lower this on purpose if a page really dropped"
                         " one." % flags)
    assert {dotted for _page, dotted, _named in found} == {
        "multivac_rsi.activity", "multivac_rsi.monitoring.server", "multivac_rsi.run_config",
        "multivac_rsi.runs", "multivac_rsi.storage"}


def test_the_activity_flag_the_manual_names_only_in_prose_is_real():
    """``--no-inferred`` is named in the paragraph, never on a command line.

    So the extractor above cannot reach it, and this says so rather than
    leaving the sentence unpinned. It is also the shape to copy when a page
    starts explaining a flag in prose: name it here, or the only thing holding
    it is that someone reread the paragraph.
    """
    declared = declared_flags(entry_file("multivac_rsi.activity"))
    for flag in ("--inferred", "--no-inferred"):
        assert flag in declared, f"{flag} is not declared in the module that runs it"
    text = prose("docs/USER_MANUAL.md")
    assert "`--no-inferred`" in text, "the manual stopped naming --no-inferred in prose"
    assert "`--inferred`" in text


#: The forms of one claim these pages retracted, and what a page has to do to
#: carry the words anyway.
#:
#: ``opencode`` and ``pi`` had "zero runs, zero example configurations" behind
#: them until 2026-11-05. The manual stopped saying so on 2026-11-21, and a
#: review then found two more pages still saying it -- one of them citing, in
#: support, the very page that retracted it -- while a fourth said 10 and 7
#: runs. A page may still carry the words in order to say they were wrong, and
#: that takes two things at once: the words inside a quotation, and the
#: retraction beside them. Both, because an excuse either evidence alone can
#: satisfy is the hole it was meant to close -- a page that merely has "the
#: earlier" numbers somewhere near would otherwise be free to assert them.
RETRACTED = ("零次运行", "零个示例配置", "zero runs", "zero example configurations",
             "never been exercised")
RETRACTION = ("原来写的是", "不再为真", "it corrects", "the earlier")
QUOTATION = re.compile("「[^」]*」|“[^”]*”|\"[^\"]*\"")


def tracked_pages():
    """Every Markdown page git has, which is the universe this claim was found in.

    Not ``PAGES``: all five live occurrences were outside those six pages, and
    that six-page universe is exactly why no test here saw them. ``git
    ls-files`` rather than a glob, as three other tests in this suite do, so an
    untracked copy cannot fail this and an untracked page cannot hide in it.
    """
    listed = subprocess.run(["git", "ls-files", "*.md"], cwd=REPO, check=True,
                            capture_output=True, text=True).stdout.split()
    return [name for name in listed if (REPO / name).is_file()]


def claims_in(text):
    """``(form, quoted, retracted)`` for each occurrence of each form in one page.

    Line wrapping is undone first, like ``prose`` above, because a claim wraps
    across lines like any other sentence; fenced blocks are *not* removed,
    since a retracted claim inside an example is read by the same person.
    """
    text = re.sub(r"\s*\n\s*", " ", text)
    spans = [span.span() for span in QUOTATION.finditer(text)]
    for form in RETRACTED:
        for match in re.finditer(re.escape(form), text):
            window = text[max(0, match.start() - 220):match.end() + 220]
            yield (form,
                   any(start <= match.start() and match.end() <= end for start, end in spans),
                   any(marker in window for marker in RETRACTION))


def judged(text):
    """``(live, allowed)``: the forms a page may not carry, and the ones it retracts.

    The rule itself, in one place and only one, so that a test can put a shape
    in front of it. Written as two lists out of one branch for the same reason:
    a second copy of ``quoted and retracted`` elsewhere would be a rule that
    changing this one cannot break.
    """
    live, allowed = [], []
    for form, quoted, retracted in claims_in(text):
        (allowed if quoted and retracted else live).append(form)
    return live, allowed


def test_no_tracked_page_still_says_those_two_engines_were_never_run():
    """A retracted claim, hunted across every page rather than the six.

    This is the one guard here that is a prohibition rather than a reference
    check, and it is scoped to the whole repository on purpose: the claim was
    retracted in the release notes on 2026-11-05, the manual was corrected on
    2026-11-21, and ``docs/DEPLOYMENT_GUIDE.md`` and ``docs/RSI_CORE.md`` went
    on asserting it -- in two of the three wordings -- because every test in
    this file reads six pages. What it cannot check is the opposite direction:
    that the pages which now state the counts state the same counts. Those
    numbers live in ``docs/HARNESS_AVAILABILITY.md`` and release-notes entry 3,
    and two other pages copy them.
    """
    live, allowed = [], []
    pages = tracked_pages()
    for name in pages:
        here, excused = judged((REPO / name).read_text(encoding="utf-8"))
        live.extend((name, form) for form in here)
        allowed.extend((name, form) for form in excused)
    live = sorted(set(live))
    assert live == [], (
        "these pages still carry a claim the release notes retracted on 2026-11-05. Say what was"
        " run (docs/HARNESS_AVAILABILITY.md), or quote the old words and name the retraction: %r"
        % live)
    # What is left has to be real, or this passes by reading nothing. Measured
    # at the commit this was written on: four occurrences on the two pages that
    # quote the old words in order to correct them -- two in
    # docs/RELEASE_NOTES.md, inside corner brackets, and two in
    # docs/USER_MANUAL.md, inside double quotes. Five more were live, across two
    # pages, and are what this batch removed.
    assert len(allowed) >= 4, ("the quotation-and-retraction path reads %d occurrences of 4, so it"
                               " is no longer measuring anything" % len(allowed))
    assert len({name for name, _ in allowed}) >= 2, ("one page carries every quotation of it: %r"
                                                     % sorted(set(allowed)))
    # And the universe, because "nothing live" is also what reading no page
    # gives: 467 tracked Markdown files when this was written, 233 of them
    # under docs/ and 5 the skill's.
    assert len(pages) >= 440, ("this read %d pages of 467; raise or lower it on purpose, but a"
                               " universe that lost 27 pages is a different check" % len(pages))


def test_what_lets_a_page_keep_the_old_words_and_what_does_not():
    """The two evidences, on the two shapes no page in the repository has.

    Every occurrence on a real page has both evidences or neither, so the
    corpus alone cannot tell *both* from *either*: ``or`` in place of ``and``
    was measured against the pages and nothing went red. These four shapes are
    what makes the conjunction a rule rather than a sentence in a docstring --
    and a page that quotes the old words while saying nothing about the
    retraction is the shape it is really for.
    """
    assert judged("这一条原来写的是「零次运行」，2026-11-05 起不再为真") == ([], ["零次运行"])
    assert judged("这两个引擎：「零次运行」") == (["零次运行"], [])
    assert judged("原来写的是零次运行，不再为真") == (["零次运行"], [])
    assert judged("zero runs") == (["zero runs"], [])


@pytest.mark.parametrize("other", ["--rows", "--survey", "--no-inferred"])
def test_the_refusal_the_pages_quote_is_the_one_the_command_prints(tmp_path, capsys, other):
    """The quoted text, the exit status, and the program that produces them.

    Every other test here reads files, and a review measured what that leaves
    open: the stem table proves this message is somewhere in ``src/``, so
    changing the tail of the message in the parser left the whole suite green,
    and so did replacing ``parser.error`` with ``parser.exit(1, <the same
    text>)``. So this runs the command on each combination it refuses, compares
    the last line of stderr with the string the pages quote, character for
    character, and the status with the 2 argparse exits with. The expected text
    is taken from the pages rather than written here, so the page and the
    program cannot drift apart without this failing.
    """
    # Imported here, not at the top: nothing else in this file imports the
    # platform, and collecting these tests should not depend on a checkout
    # whose generated metadata is in place.
    from multivac_rsi.activity.__main__ import main
    quoted = sorted({fragment for _, fragment in quoted_messages()
                     if "prints the inferred calls alone" in fragment})
    assert len(quoted) == 1, ("the pages quote this refusal in %d wordings, so there is no one"
                              " string to compare: %r" % (len(quoted), quoted))
    with pytest.raises(SystemExit) as stopped:
        main([str(tmp_path), "--inferred", other])
    assert stopped.value.code == 2, (
        "argparse's own refusal exits 2; %r means something other than parser.error ended it"
        % (stopped.value.code,))
    printed = capsys.readouterr().err.splitlines()
    assert printed[-1:] == [quoted[0]], ("the pages and the command disagree about this refusal:"
                                         " %r" % (printed[-1:],))


def test_the_no_site_profile_refusal_the_pages_quote_is_the_sentence_the_code_builds():
    """The directory name inside a quoted refusal, pinned to the code that prints it.

    This one is here because it broke. The rename to ``multivac_rsi`` rewrote the
    package name everywhere, and inside this quote it also rewrote a path the
    program prints with a hyphen -- the config directory is
    ``site_profile.CONFIG_DIR_NAME``, the distribution's spelling, not the
    package's. Nothing caught it: the ``REFUSALS`` stem for this message is
    ``no site profile for this machine``, 30 characters of a 330-character
    sentence, and the directory name is in the part no stem reaches.

    So the sentence is compared with the one the code builds, character for
    character. The pages abbreviate the per-machine config home as ``<config>``,
    which is exactly what ``where_to_put_one`` produces when ``XDG_CONFIG_HOME``
    is that string -- so the abbreviation costs nothing here, and every other
    part of the sentence (the directory, the template file, the variable name,
    the marker file) is pinned. The expected text comes from the code and the
    quoted text from the pages; neither is written out here.
    """
    from multivac_rsi.site_profile import where_to_put_one
    quoted = sorted({fragment for _, fragment in quoted_messages()
                     if "no site profile for this machine" in fragment})
    assert len(quoted) == 1, ("the pages quote this refusal in %d wordings, so there is no one"
                              " string to compare: %r" % (len(quoted), quoted))
    built = where_to_put_one({"XDG_CONFIG_HOME": "<config>"})
    assert quoted[0].startswith("no site profile for this machine"), (
        "this quote no longer starts with the launcher's own clause: %r" % (quoted[0],))
    assert built in quoted[0], (
        "the page and site_profile.where_to_put_one disagree about this sentence.\n"
        "the code builds: %r\nthe page quotes: %r" % (built, quoted[0]))


def test_every_launcher_flag_the_manual_names_is_one_the_launcher_has():
    """The manual's own list, against argparse's own options.

    A flag named in prose and absent from the parser reads as a feature; a flag
    the launch now needs and the manual never names reads as a bug in the
    launch. Both halves are pinned, and the universe on each side is produced
    rather than retyped: every `--word` in the manual that the launcher could
    plausibly own, and every option string argparse holds.
    """
    import argparse

    spec = importlib.util.spec_from_file_location("launch_example",
                                                  REPO / "scripts/launch_example.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    parsers: list[argparse.ArgumentParser] = []
    real = argparse.ArgumentParser.parse_args

    def capture(self, *args, **kwargs):
        parsers.append(self)
        raise SystemExit(0)

    argparse.ArgumentParser.parse_args = capture
    try:
        with pytest.raises(SystemExit):
            module.main(["x", "y"])
    finally:
        argparse.ArgumentParser.parse_args = real
    assert len(parsers) == 1
    flags = {name for action in parsers[0]._actions for name in action.option_strings}
    assert "--allow-uncommitted" in flags, "the fix's own flag"

    manual = (REPO / "docs/USER_MANUAL.md").read_text(encoding="utf-8")
    section = manual[manual.index("What `launch_example.py` does"):]
    section = section[:section.index("## 7.")]
    named = set(re.findall(r"`(--[a-z][a-z-]+)[ >`]", section + " "))
    # Flags of the controller, not of the launcher, are named in the same prose.
    controller = {"--check", "--check-plugins", "--overlay", "--resume"}
    assert (named - controller) <= flags, sorted((named - controller) - flags)
    # And the launcher's own refusal is documented, since it stops every launch.
    assert "--allow-uncommitted" in named
