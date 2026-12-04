"""Distribution metadata a source tree generates from its own ``pyproject.toml``.

The platform runs from source trees, not from installs. The controller runs a
``git archive HEAD`` snapshot mounted on ``PYTHONPATH``; ``src/multivac_rsi.egg-info``
is a build artifact and is git-ignored, so ``git archive`` never writes one, so
no snapshot carries one. ``importlib.metadata`` then finds no ``multivac_rsi``
distribution in the tree the controller is running, and every entry-point group
a configuration selects from resolves to nothing. The measured symptom is a
launch that stops at its first check with ``plugin selection requires exactly
one multivac_rsi.task_setups:configured; found 0`` -- and because that check runs
before any run directory exists, with nothing but a generic message, four
launches were spent on it and the cause was misread three times.

A fresh ``git worktree add`` has the same hole for the same reason: without
``src/multivac_rsi.egg-info`` roughly ninety tests fail on entry-point resolution,
and before this module the documented remedy was ``pip wheel``.

That remedy is not simply broken, and the first version of this docstring said
it was. Measured on this control host: with build isolation on, ``pip wheel
--no-deps .`` from a clean ``git archive`` extract succeeds and produces
``multivac_rsi-0.1.0``, because the configured index serves a modern setuptools. It
is ``--no-build-isolation`` that fails silently -- the system setuptools is
59.6.0, older than ``[project]``, and it then builds ``UNKNOWN-0.0.0``, writes
no egg-info and exits 0.

So "pip cannot build this" is not the reason for a generator. The reason is
what the generator is *for*: ``verify_snapshot`` has to recompute the expected
bytes for a snapshot it is about to reuse, on a read-only tree, at launch time,
with no network, no index and no build step -- and get the same answer every
time. A build is none of those things. Writing the bytes is the cheap half of
this module; being able to recompute them is the half that matters.

So this module writes that metadata itself, from the tree's own committed
``pyproject.toml`` and nothing else::

    python -m multivac_rsi.snapshot_metadata            # this checkout
    python -m multivac_rsi.snapshot_metadata --check    # say what differs, write nothing

Generated, not added
--------------------
``scripts/launch_example.py`` refuses a snapshot that is not a ``git archive``
of the commit it names, because one snapshot had an ``src/multivac_rsi.egg-info``
written into it by hand and every run launched from it reported a commit whose
tree it was not running. That refusal stays. What makes this module's output a
different thing from that workaround is that it is a *function of the commit*:
:func:`generated_files` reads only committed bytes and is deterministic, so the
expected content can be recomputed from the snapshot at any later time and
compared. Metadata somebody typed cannot be. ``verify_snapshot`` therefore
accepts exactly these paths with exactly these bytes and nothing else under the
egg-info directory -- so the hand-written case is still refused, and so is
metadata that has drifted from the ``pyproject.toml`` beside it.

Deliberately not setuptools' whole output
-----------------------------------------
Three files, not the six an ``egg_info`` build writes. ``PKG-INFO`` (enough for
``importlib.metadata`` to see a distribution and name it), ``entry_points.txt``
(the point of the exercise) and ``top_level.txt``. ``SOURCES.txt``,
``requires.txt`` and ``dependency_links.txt`` are left out: nothing in this
platform reads ``multivac_rsi``'s own requirements or file manifest through
``importlib.metadata``, and every file generated is a file that has to stay
recomputable. ``PKG-INFO`` is the minimum RFC 822 header rather than a copy of
the README for the same reason.

Groups, declared and undeclared
-------------------------------
Only what ``pyproject.toml`` declares is written, and all of it:

* ``[project.scripts]`` becomes ``[console_scripts]``, which is why an
  installed ``entry_points.txt`` carries one section more than the
  ``[project.entry-points."..."]`` count.
* A declared group with no entries becomes a section header with no entries,
  the way setuptools writes it. That is a statement in the file rather than an
  absence.
* A group the code reads but ``pyproject.toml`` never declares gets no section
  -- ``multivac_rsi.adapters``, ``multivac_rsi.agent_profiles``, ``multivac_rsi.runtimes``,
  ``multivac_rsi.backends``, ``multivac_rsi.runtime_deployments``,
  ``multivac_rsi.backend_deployments``, ``multivac_rsi.devices``,
  ``multivac_rsi.trainers``, ``multivac_rsi.evaluation_adapters``,
  ``multivac_rsi.harness_engines`` and ``multivac_rsi.layer_activations`` are
  pure extension points, declared nowhere
  on purpose so another distribution can register into them, and inventing an
  empty section for them here would quietly turn this module into a second
  declaration of what the platform ships. ``docs/REGISTRATIONS.md`` is the one
  place that says which groups exist.

Why metadata at all, when harness engines went the other way
------------------------------------------------------------
``harness_engine.BUILTIN_ENGINES`` is a table in code precisely because an
entry-point group cannot reach either of the two places that resolve
``agent.harness``. The same argument applies to ``task_setups`` and to every
other group the controller resolves, and ``docs/REGISTRATIONS.md`` now records
it: this module is the bridge that unblocks launching today, not the end state.
It closes the controller half of the gap only. The worker half -- the protected
runtime bundle, whose members must all live under ``src/multivac_rsi/`` -- cannot
hold an egg-info at all, which is why no amount of generated metadata can
replace moving those tables into code.

TOML
----
The reader below is a deliberate minimum rather than ``tomllib``: this
interpreter is 3.10 and has none, and ``tomli`` is present on this host but is
not a declared dependency. Two readers would mean a snapshot generated on one
machine and verified on another could disagree about its own bytes, so there is
one reader everywhere. ``tests/test_snapshot_metadata.py`` pins it against a
real TOML parser on the whole repository ``pyproject.toml`` wherever one is
importable.
"""
from __future__ import annotations

import sys
from pathlib import Path, PurePosixPath

#: ``[project.scripts]`` is written under this group, as setuptools writes it.
SCRIPTS_GROUP = "console_scripts"

#: The metadata version the generated ``PKG-INFO`` declares.
METADATA_VERSION = "2.1"


def parse_tables(text: str) -> dict[tuple[str, ...], dict]:
    """Table path -> its own keys, for the subset ``pyproject.toml`` needs here.

    Enough TOML to read ``[project]``, ``[project.scripts]``, every
    ``[project.entry-points."<group>"]`` and
    ``[tool.setuptools.packages.find]``: table headers with quoted or bare
    segments, basic-string values, and single- or multi-line arrays of basic
    strings. A value of any other shape is kept as the raw text after ``=``,
    because no caller here reads one and silently dropping it would make this
    reader look like it understood more than it does.
    """
    tables: dict[tuple[str, ...], dict] = {}
    path: tuple[str, ...] = ()
    pending: list[str] = []
    key = ""
    for raw in text.splitlines():
        line = _without_comment(raw).strip() if not pending else raw.strip()
        if not line and not pending:
            continue
        if not pending and line.startswith("["):
            if line.startswith("[["):
                raise ValueError("arrays of tables are not read here: " + line)
            if not line.endswith("]"):
                raise ValueError("unterminated table header: " + line)
            path = _header(line[1:-1])
            tables.setdefault(path, {})
            continue
        if not pending:
            key, separator, value = line.partition("=")
            if not separator:
                raise ValueError("line is neither a table header nor key = value: " + line)
            key, value = key.strip(), value.strip()
        else:
            value = " ".join(pending) + " " + _without_comment(line).strip()
            pending = []
        if value.count("[") != value.count("]") or value.count("{") != value.count("}"):
            pending = [value]
            continue
        tables.setdefault(path, {})[_unquote(key)] = _value(value)
    if pending:
        raise ValueError("unterminated value: " + pending[0])
    return tables


def _without_comment(line: str) -> str:
    """``line`` up to a ``#`` that is not inside a string."""
    quote = ""
    for index, character in enumerate(line):
        if quote:
            if character == "\\" and quote == '"':
                continue
            if character == quote:
                quote = ""
        elif character in "\"'":
            quote = character
        elif character == "#":
            return line[:index]
    return line


def _header(inside: str) -> tuple[str, ...]:
    """A table header's segments, each unquoted, so a dotted group stays whole."""
    segments, current, quote = [], "", ""
    for character in inside:
        if quote:
            current += character
            if character == quote:
                quote = ""
        elif character in "\"'":
            quote = character
            current += character
        elif character == ".":
            segments.append(current)
            current = ""
        else:
            current += character
    segments.append(current)
    return tuple(_unquote(segment.strip()) for segment in segments)


def _unquote(token: str) -> str:
    token = token.strip()
    if len(token) >= 2 and token[0] == token[-1] and token[0] in "\"'":
        body = token[1:-1]
        if token[0] == "'":
            return body
        return body.replace('\\"', '"').replace("\\\\", "\\")
    return token


def _value(text: str):
    """A basic string, or a list of them, or the raw text for any other shape."""
    if text.startswith("[") and text.endswith("]"):
        inside = text[1:-1].strip()
        if not inside:
            return []
        items = [item.strip() for item in _split_commas(inside)]
        if all(len(item) >= 2 and item[0] == item[-1] and item[0] in "\"'" for item in items):
            return [_unquote(item) for item in items]
        return text
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "\"'":
        return _unquote(text)
    return text


def _split_commas(inside: str) -> list[str]:
    parts, current, quote, depth = [], "", "", 0
    for character in inside:
        if quote:
            current += character
            if character == quote:
                quote = ""
            continue
        if character in "\"'":
            quote = character
        elif character in "[{":
            depth += 1
        elif character in "]}":
            depth -= 1
        elif character == "," and depth == 0:
            parts.append(current)
            current = ""
            continue
        current += character
    if current.strip():
        parts.append(current)
    return parts


def entry_points_text(tables: dict[tuple[str, ...], dict]) -> str:
    """The ``entry_points.txt`` a tree's declarations generate, or ``""``.

    Sections and the names inside them are sorted, as setuptools writes them,
    so the bytes are a function of the declarations and not of their order in
    the file.
    """
    groups: dict[str, dict[str, str]] = {}
    scripts = tables.get(("project", "scripts"))
    if scripts is not None:
        groups[SCRIPTS_GROUP] = dict(scripts)
    for path, entries in tables.items():
        if len(path) == 3 and path[:2] == ("project", "entry-points"):
            groups[path[2]] = dict(entries)
    if not groups:
        return ""
    sections = []
    for group in sorted(groups):
        lines = ["[" + group + "]"]
        lines += [name + " = " + str(groups[group][name]) for name in sorted(groups[group])]
        sections.append("\n".join(lines) + "\n")
    return "\n".join(sections)


def package_roots(tables: dict[tuple[str, ...], dict]) -> list[str]:
    """The declared package roots of one ``pyproject.toml``, ``["src"]`` by default."""
    where = tables.get(("tool", "setuptools", "packages", "find"), {}).get("where")
    if isinstance(where, list) and all(isinstance(item, str) for item in where) and where:
        return list(where)
    return ["src"]


_package_roots = package_roots


def top_level_text(tree: Path, roots: list[str]) -> str:
    """The top-level importable names under the declared package roots."""
    names = set()
    for root in roots:
        folder = Path(tree) / root
        if not folder.is_dir():
            continue
        for entry in folder.iterdir():
            if entry.is_dir() and (entry / "__init__.py").is_file():
                names.add(entry.name)
            elif entry.is_file() and entry.suffix == ".py" and entry.stem != "setup":
                names.add(entry.stem)
    return "".join(name + "\n" for name in sorted(names))


def egg_info_dir(tables: dict[tuple[str, ...], dict]) -> str | None:
    """Where the metadata goes, relative to the tree, or ``None`` if nowhere.

    The first declared package root, so the directory lands on the same
    ``PYTHONPATH`` entry the package itself is imported from.
    """
    name = tables.get(("project",), {}).get("name")
    if not isinstance(name, str) or not name:
        return None
    root = _package_roots(tables)[0].strip("/")
    folder = name.replace("-", "_") + ".egg-info"
    return folder if root in ("", ".") else root + "/" + folder


def generated_files(tree) -> dict[str, bytes]:
    """Relative path -> bytes, for every metadata file ``tree`` generates.

    That is the tree's own distribution and every plugin distribution it
    carries as source under ``plugins/<dist>/`` (:mod:`multivac_rsi.plugin_trees`),
    each generated from its own ``pyproject.toml`` and nothing else, so a
    snapshot's plugins resolve the way its core does and ``verify_snapshot``
    recomputes both the same way. No plugin is named here: every directory
    there with a ``pyproject.toml`` is one distribution.

    Empty when the tree has no ``pyproject.toml``, or none that declares a
    distribution name and version: there is then nothing to generate from, and
    an egg-info in such a tree is an addition rather than a generated file.
    """
    tree = Path(tree)
    files = _distribution_files(tree)
    if not files:
        return {}
    for plugin in plugin_trees(tree):
        prefix = plugin.relative_to(tree).as_posix() + "/"
        files.update({prefix + path: content for path, content in _distribution_files(plugin).items()})
    return files


#: The directory of a source tree that holds plugin distributions as source.
PLUGINS_DIR = "plugins"


def plugin_trees(tree) -> list[Path]:
    """Every plugin distribution ``tree`` carries as source, sorted by directory.

    The same listing as :func:`multivac_rsi.plugin_trees.plugin_trees`; this module
    keeps importing nothing else from the platform, because a launcher runs it
    against snapshots of other commits.
    """
    folder = Path(tree) / PLUGINS_DIR
    if not folder.is_dir():
        return []
    return sorted(entry for entry in folder.iterdir()
                  if entry.is_dir() and (entry / "pyproject.toml").is_file())


def _distribution_files(tree: Path) -> dict[str, bytes]:
    """The generated files of the one distribution whose ``pyproject.toml`` is at ``tree``."""
    pyproject = tree / "pyproject.toml"
    if not pyproject.is_file():
        return {}
    tables = parse_tables(pyproject.read_text(encoding="utf-8"))
    project = tables.get(("project",), {})
    name, version = project.get("name"), project.get("version")
    folder = egg_info_dir(tables)
    if folder is None or not isinstance(version, str) or not version:
        return {}
    files = {
        folder + "/PKG-INFO": (f"Metadata-Version: {METADATA_VERSION}\n"
                               f"Name: {name}\nVersion: {version}\n").encode("utf-8"),
        folder + "/top_level.txt": top_level_text(tree, _package_roots(tables)).encode("utf-8"),
    }
    entry_points = entry_points_text(tables)
    if entry_points:
        files[folder + "/entry_points.txt"] = entry_points.encode("utf-8")
    return files


def differences(tree, expected=None) -> list[tuple[str, str]]:
    """``(path, "absent"|"differs")`` for every generated file the tree lacks."""
    tree = Path(tree)
    expected = generated_files(tree) if expected is None else expected
    found = []
    for path, content in sorted(expected.items()):
        here = tree / path
        if not here.is_file():
            found.append((path, "absent"))
        elif here.read_bytes() != content:
            found.append((path, "differs"))
    return found


def orphan_metadata(tree, expected=None) -> list[str]:
    """``*.egg-info`` directories this tree declares no distribution for.

    ``differences`` only walks what is expected, so a distribution that was
    deleted left its generated metadata on disk and the check stayed green at
    ``N/N``: the tree still held an ``entry_points.txt`` for a distribution that
    is gone, and entry points resolve out of exactly those files, so the stale
    name still loaded. Only whole orphaned directories are reported -- an extra
    file inside a live distribution's metadata is what an editable install
    leaves, and refusing that would make the check unusable on a machine that
    has one.
    """
    tree = Path(tree)
    expected = generated_files(tree) if expected is None else expected
    declared = {path.rsplit("/", 1)[0] for path in expected}
    roots = [tree / "src"] + [plugin / "src" for plugin in plugin_trees(tree)]
    found = []
    for root in roots:
        if not root.is_dir():
            continue
        for item in sorted(root.glob("*.egg-info")):
            relative = item.relative_to(tree).as_posix()
            if item.is_dir() and relative not in declared:
                found.append(relative)
    return found


def distribution_identity(body: bytes) -> tuple[str | None, str | None]:
    """``(name, version)`` from a ``PKG-INFO`` header block, or ``(None, None)``.

    Only the headers before the first blank line: a long description can
    contain anything, a line beginning ``Name:`` among it.
    """
    name = version = None
    for raw in body.split(b"\n"):
        line = raw.rstrip(b"\r")
        if not line:
            break
        if line.startswith(b"Name:"):
            name = line[len(b"Name:"):].strip().decode("utf-8", "replace")
        elif line.startswith(b"Version:"):
            version = line[len(b"Version:"):].strip().decode("utf-8", "replace")
    return name, version


def shortfalls(tree, expected=None) -> list[tuple[str, str]]:
    """``differences`` minus the one case where a real build legitimately wins.

    A tree that setuptools has built carries a far richer ``PKG-INFO`` than
    this module writes: ``Metadata-Version: 2.4``, the dependencies, the whole
    README as the long description. That file is not what makes an entry point
    resolvable -- ``entry_points.txt`` is, and ``PKG-INFO`` only has to agree
    on the name and version those entries are attributed to. Requiring byte
    equality there would mean overwriting complete metadata with this module's
    minimum and losing ``Requires-Dist`` for nothing.

    Measured, not assumed: this checkout carries setuptools' ``PKG-INFO`` and
    its entry points resolve -- the full suite passes on it. So the condition
    worth holding a tree to is this one.

    Absent is still absent, and every other generated file is still byte-exact.
    """
    tree = Path(tree)
    expected = generated_files(tree) if expected is None else expected
    found = []
    for path, content in sorted(expected.items()):
        here = tree / path
        if not here.is_file():
            found.append((path, "absent"))
            continue
        on_disk = here.read_bytes()
        if on_disk == content:
            continue
        if PurePosixPath(path).name != "PKG-INFO":
            found.append((path, "differs"))
            continue
        if distribution_identity(on_disk) != distribution_identity(content):
            found.append((path, "names a different distribution"))
    return found


def write(tree) -> list[str]:
    """Write every generated file that is absent or differs; return those paths.

    Idempotent, and it writes nothing where the bytes already match, so a tree
    that already carries its own generated metadata is left untouched -- no
    modification time moves and nothing is rewritten under a running
    controller. Each file is staged beside its destination and renamed onto it,
    so two launches generating the same commit at once cannot show a third
    reader a half-written section, and a staging file is removed again if
    writing it fails rather than left behind for ``verify_snapshot`` to report
    as an addition.
    """
    tree = Path(tree)
    expected = generated_files(tree)
    written = []
    for path, _why in differences(tree, expected):
        target = tree / path
        target.parent.mkdir(parents=True, exist_ok=True)
        staging = target.with_name(target.name + ".generating")
        try:
            staging.write_bytes(expected[path])
            staging.replace(target)
        except BaseException:
            staging.unlink(missing_ok=True)
            raise
        written.append(path)
    return written


def main(argv=None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("tree", nargs="?", default=str(Path(__file__).resolve().parents[2]),
                        help="the source tree to generate into; this checkout by default")
    parser.add_argument("--check", action="store_true",
                        help="report what differs and write nothing")
    args = parser.parse_args(argv)
    expected = generated_files(args.tree)
    if not expected:
        print(f"{args.tree} declares no distribution to generate metadata for")
        return 1
    found = differences(args.tree)
    orphans = orphan_metadata(args.tree, expected)
    if args.check:
        for path, why in found:
            print(f"{why}: {path}")
        for path in orphans:
            print(f"orphan: {path} (no distribution in this tree declares it)")
        print(f"{len(expected) - len(found)}/{len(expected)} generated files already match")
        return 1 if found or orphans else 0
    for path in write(args.tree):
        print("wrote " + path)
    print(f"{len(expected)} generated files in {args.tree}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
