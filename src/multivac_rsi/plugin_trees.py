"""Plugin distributions a source tree carries, and the package code a plugin ships.

Every evaluation is a plugin, and a plugin is an ordinary Python distribution:
it declares its registrations as entry points, and the platform finds it only
through those entry points (:func:`multivac_rsi.plugin_reference.installed`). There
is no list of "the platform's own" plugins anywhere in this package, because
there are none. This module answers the two questions that distribution
metadata alone does not, for a platform that runs from source trees rather
than from installs.

Where an installed plugin is found
----------------------------------
A distribution installed into the interpreter (``pip install``) is found the
usual way and needs nothing from here. A controller, though, runs a
``git archive HEAD`` snapshot on ``PYTHONPATH`` (``scripts/launch_example.py``),
and so does every checkout a test suite runs in. A source tree may therefore
carry plugin distributions *as source*: each directory ``plugins/<dist>/``
holding its own ``pyproject.toml`` is one distribution, exactly as it would be
in its own repository. :mod:`multivac_rsi.snapshot_metadata` generates their
``*.egg-info`` from those ``pyproject.toml`` files the same way it generates
the core's, and :func:`activate` puts their package roots on ``sys.path`` right
after the core's own, so the snapshot's plugins are the commit's plugins and an
older wheel installed elsewhere cannot shadow them.

``plugins/`` is a location, like ``site-packages``, not a list: nothing here
names a distribution, and a third party's distribution dropped into it is
treated exactly like one this repository ships. Activation is a no-op when
``multivac_rsi`` itself was imported from anywhere but a source tree's ``src/``
(an installed wheel, or a worker's copied runtime).

What a plugin ships to a worker
-------------------------------
A worker never sees distribution metadata: the platform copies package
directories to it and pins them by digest. A plugin therefore names the
top-level packages its worker code imports, and the platform's transports
(:func:`multivac_rsi.agent_cpu.stage_platform_runtime`,
:class:`multivac_rsi.evaluation_execution.ComputeEvaluationAdapter`) copy and
digest them beside ``multivac_rsi``. :func:`package_dir` and :func:`package_file`
find a package's files from where it was actually imported, which is how a
third party's plugin does it too.
"""
from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path

#: The directory of a source tree that holds plugin distributions as source.
#: ``multivac_rsi.snapshot_metadata`` reads the same directory to generate their
#: metadata. Nothing here imports that module: ``import multivac_rsi`` activates
#: plugin trees, and ``python -m multivac_rsi.snapshot_metadata`` must not find
#: itself already imported when it starts.
PLUGINS_DIR = "plugins"

#: A top-level importable package name.
_PACKAGE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_FIND = re.compile(r"^\[tool\.setuptools\.packages\.find\]\s*$(?P<body>.*?)(?=^\[|\Z)", re.M | re.S)
_WHERE = re.compile(r"^where\s*=\s*\[(?P<items>[^\]]*)\]", re.M)


def plugin_trees(tree) -> list[Path]:
    """Every plugin distribution ``tree`` carries as source, sorted by directory."""
    folder = Path(tree) / PLUGINS_DIR
    if not folder.is_dir():
        return []
    return sorted(entry for entry in folder.iterdir()
                  if entry.is_dir() and (entry / "pyproject.toml").is_file())


def _package_roots(pyproject: Path) -> list[str]:
    """``[tool.setuptools.packages.find] where``, ``["src"]`` by default (as snapshot_metadata reads it)."""
    section = _FIND.search(pyproject.read_text(encoding="utf-8"))
    where = _WHERE.search(section["body"]) if section else None
    if where:
        items = re.findall(r"[\"']([^\"']+)[\"']", where["items"])
        if items:
            return items
    return ["src"]


def import_roots(tree) -> list[Path]:
    """The ``sys.path`` entries the plugin distributions in ``tree`` import from."""
    roots = []
    for plugin in plugin_trees(tree):
        roots.extend(plugin / root for root in _package_roots(plugin / "pyproject.toml")
                     if (plugin / root).is_dir())
    return roots


def source_tree() -> Path | None:
    """The source tree ``multivac_rsi`` was imported from, or ``None`` if not from one."""
    package = Path(__file__).resolve().parent
    src = package.parent
    tree = src.parent
    if src.name != "src" or not (tree / "pyproject.toml").is_file():
        return None
    return tree


def activate() -> list[str]:
    """Put the plugin distributions of ``multivac_rsi``'s own source tree on ``sys.path``.

    Inserted directly after the entry ``multivac_rsi`` is imported from, so the
    tree's plugins take precedence over anything installed, the way the tree's
    own ``multivac_rsi`` does. Idempotent; returns the entries it added.
    """
    tree = source_tree()
    if tree is None:
        return []
    src = str(tree / "src")
    resolved = [str(Path(entry).resolve()) if entry else entry for entry in sys.path]
    try:
        position = resolved.index(src) + 1
    except ValueError:
        position = len(sys.path)
    added = []
    for root in import_roots(tree):
        text = str(root)
        if text in sys.path or str(root.resolve()) in resolved:
            continue
        sys.path.insert(position + len(added), text)
        added.append(text)
    if added:
        importlib.invalidate_caches()
    return added


def top_level(value) -> str:
    """The top-level package of a module name, a module, a class or an instance."""
    if isinstance(value, str):
        name = value
    else:
        name = getattr(value, "__module__", None) if not hasattr(value, "__spec__") else value.__name__
        if not isinstance(name, str):
            name = type(value).__module__
    return name.partition(".")[0]


def package_dir(name: str) -> Path:
    """The directory a top-level package is imported from."""
    if not isinstance(name, str) or not _PACKAGE.fullmatch(name):
        raise ValueError("not a top-level package name: " + repr(name))
    spec = importlib.util.find_spec(name)
    locations = list(spec.submodule_search_locations or ()) if spec is not None else []
    if len(locations) != 1:
        raise ValueError("package " + name + " is not importable as one regular package directory")
    return Path(locations[0]).resolve()


def package_file(reference: str) -> Path:
    """``"<package>/<path>"`` -> that file, wherever the package was imported from.

    How a plugin's protocol fingerprint names a source file of its own and one
    of the platform's (``"multivac_rsi/services.py"``) in one manifest, without
    assuming the two live in the same tree.
    """
    package, separator, relative = str(reference).partition("/")
    if not separator or not relative or ".." in Path(relative).parts:
        raise ValueError("a package file reference is <package>/<relative path>: " + repr(reference))
    return package_dir(package) / relative


def package_files(name: str):
    """``(relative posix path, file)`` for every file a package ships to a worker.

    Bytecode caches are left out, as every transport here leaves them out.
    """
    root = package_dir(name)
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root)
        if "__pycache__" in relative.parts or path.suffix == ".pyc":
            continue
        if path.is_symlink():
            raise ValueError("runtime package " + name + " must not contain links: " + relative.as_posix())
        if path.is_file():
            yield relative.as_posix(), path


def runtime_packages(names) -> tuple[str, ...]:
    """Validated, de-duplicated extra packages a worker runtime carries beside ``multivac_rsi``."""
    if isinstance(names, str) or not isinstance(names, (list, tuple)):
        raise ValueError("runtime packages must be a list of top-level package names")
    found = []
    for name in names:
        if not isinstance(name, str) or not _PACKAGE.fullmatch(name) or name == "multivac_rsi":
            raise ValueError("runtime packages name top-level packages other than multivac_rsi: " + repr(name))
        if name in found:
            raise ValueError("runtime package listed twice: " + name)
        found.append(name)
    return tuple(found)
