"""Where a configured plugin's code comes from.

A run selects its backend, adapters, task setup, driver service and task
evaluation by name, and until now a name meant one thing: an entry point of an
installed distribution. So support for a library could only arrive as another
module inside the platform's package. That is how the old ``score_backends/``
reached thirty-six files for benchmarks that have nothing to do with each
other, and why adding a library meant releasing the platform again. (Those
evaluations are now plugin distributions of their own under ``plugins/``.)

A selection may now also say where its code is::

    "harbor"                                      an installed entry point
    "harbor = my_dist.harbor:Harbor"              an importable attribute
    "harbor = package:adapters/harbor.py:Harbor"  a file the task package has
    "harbor = package:adapters/harbor:Harbor"     a directory it has

The first form is unchanged, and is still what every shipped configuration
uses. The last two are what let a task package carry its own evaluation code
instead of the platform carrying it for every task at once.

This adds no authority. The code is exactly as trusted as the configuration
that named it: both are the operator's, both are read before a run starts, and
neither is anything the Agent writes. What it does enforce is that a
package-relative reference stays inside the package -- a relative path with no
parent segments, resolved through its symlinks, and really under the package
root -- so a configuration cannot reach the rest of the filesystem through a
path it only looks like it owns.
"""
from __future__ import annotations

import functools
import hashlib
import importlib
import importlib.util
import re
import sys
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path, PurePosixPath

#: Prefix of a reference whose code the task package carries.
PACKAGE = "package:"

#: Prefix of the synthetic module name a package-carried plugin is imported as.
MODULE_PREFIX = "multivac_rsi_task_package_"


@dataclass(frozen=True)
class ConfiguredEntry:
    """An entry point a configuration supplied instead of installing one.

    Shaped like :class:`importlib.metadata.EntryPoint` -- ``name``, ``value``,
    ``group``, ``load()`` -- because every caller already reads those and none
    of them should have to care which of the two it was handed.
    """

    name: str
    value: str
    group: str
    #: The resolved file or directory, for a reference the task package carries.
    path: Path | None = None

    def load(self):
        if self.path is None:
            module, _, attribute = self.value.partition(":")
            loaded = importlib.import_module(module)
        else:
            loaded = _import_path(self.path)
            attribute = self.value.rpartition(":")[2]
        try:
            return functools.reduce(getattr, attribute.split("."), loaded)
        except AttributeError:
            raise ValueError(self.group + ":" + self.name + " loads but has no "
                             + attribute + ": " + self.value) from None


def resolve(group, selections, *, package_root=None, missing=""):
    """Resolve each selection in ``group`` to one loadable entry.

    Missing or ambiguous selections fail here, before any plugin is imported.
    ``package_root`` is the task package directory a ``package:`` reference
    resolves inside; a selection point that has no package refuses one.
    """
    if not selections:
        return ()
    resolved = []
    discovered = None
    for selection in selections:
        name, separator, value = str(selection).partition("=")
        name, value = name.strip(), value.strip()
        if not separator:
            if discovered is None:
                discovered = installed(group)
            matches = [entry for entry in discovered if entry.name == name]
            if len(matches) != 1:
                # The group is named too: "not registered" alone left an operator
                # to work out which kind of plugin the configuration had asked for.
                found = ("nothing installed in " + group + " has that name" if not matches
                         else f"{len(matches)} installed {group} entries have that name")
                if missing:
                    raise ValueError(missing + ": " + name + " (" + found + ")")
                raise ValueError(f"plugin selection requires exactly one {group}:{name}; found {len(matches)}"
                                 + (" (" + found + ")" if not matches else ""))
            resolved.append(matches[0])
        else:
            resolved.append(_configured(group, name, value, package_root))
    names = [entry.name for entry in resolved]
    if len(set(names)) != len(names):
        raise ValueError(group + " selects one name twice: "
                         + ", ".join(sorted({n for n in names if names.count(n) > 1})))
    return tuple(resolved)


def needs_package_root(selection) -> bool:
    """Whether this one selection can only be resolved against a task package."""
    name, separator, value = str(selection).partition("=")
    return bool(separator) and value.strip().startswith(PACKAGE)


def installed(group):
    """Every installed entry point in one selection group.

    Public because entry-point discovery belongs to this module alone: a caller
    that reads ``metadata.entry_points`` itself drifts from the grammar here.
    """
    discovered = metadata.entry_points()
    if hasattr(discovered, "select"):
        return list(discovered.select(group=group))
    return list(discovered.get(group, ()))


def _configured(group, name, value, package_root):
    label = group + ":" + name
    if not name:
        raise ValueError(group + " selection has no name before '='")
    if not value.startswith(PACKAGE):
        module, separator, attribute = value.partition(":")
        if not module or not separator or not attribute:
            raise ValueError(label + " must name module:attribute, or "
                             + PACKAGE + "path:attribute for code the task package carries")
        return ConfiguredEntry(name, value, group)
    relative, separator, attribute = value[len(PACKAGE):].rpartition(":")
    if not relative or not separator or not attribute:
        raise ValueError(label + " must name " + PACKAGE + "path:attribute")
    if package_root is None:
        raise ValueError(label + " loads code from the task package, which is not"
                         " known where this selection is made")
    return ConfiguredEntry(name, value, group, _inside(package_root, relative, label))


def _inside(package_root, relative, label):
    """The file or directory ``relative`` names, proven to be in the package."""
    parts = PurePosixPath(relative)
    if parts.is_absolute() or not parts.parts or ".." in parts.parts:
        raise ValueError(label + " must name a relative path inside the task package: " + relative)
    root = Path(package_root)
    try:
        root_real = root.resolve(strict=True)
        real = root.joinpath(*parts.parts).resolve(strict=True)
    except OSError:
        raise ValueError(label + " names nothing in the task package: " + relative) from None
    if real != root_real and root_real not in real.parents:
        raise ValueError(label + " resolves outside the task package: " + relative)
    if real.is_dir():
        if not (real / "__init__.py").is_file():
            raise ValueError(label + " names a directory with no __init__.py: " + relative)
    elif not real.is_file() or real.suffix != ".py":
        raise ValueError(label + " must name a .py file or a directory package: " + relative)
    return real


def _import_path(path: Path):
    """Import a file the task package carries, once per resolved path.

    The module is named after the path rather than the selection, so the same
    file selected twice -- by two adapters in one package, say -- is one module
    with one set of module-level state.
    """
    digest = hashlib.sha256(str(path).encode("utf-8")).hexdigest()[:12]
    module_name = MODULE_PREFIX + (re.sub(r"\W", "_", path.stem) or "plugin") + "_" + digest
    loaded = sys.modules.get(module_name)
    if loaded is not None:
        return loaded
    if path.is_dir():
        spec = importlib.util.spec_from_file_location(
            module_name, path / "__init__.py", submodule_search_locations=[str(path)])
    else:
        spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ValueError("task package plugin cannot be imported: " + str(path))
    module = importlib.util.module_from_spec(spec)
    # Registered before execution so dataclasses, pickling and the module's own
    # relative imports all resolve while it is still being read.
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(module_name, None)
        raise
    return module
