"""How much of the evaluation plugin code is one benchmark's code?

No evaluation is the platform's: every one is a plugin in its own distribution,
and this repository carries those distributions as source under
``plugins/<dist>/``. Some of that code serves one benchmark and could go further,
into that benchmark's task package; some is shared by several evaluations or
several benchmarks and belongs in a plugin distribution they all depend on.
Reading the import graph alone is not enough to tell them apart: a worker-side
module is named as a *string* by the evaluation that ships it, not imported, so
a second pass follows those names. And "reached by one evaluation" is not the
same as movable -- an evaluation that fifteen configurations select serves many
benchmarks -- so this joins the attribution with what the shipped
configurations actually choose.

Evaluations and evaluation adapters are found the way the platform finds them,
through the entry points of installed distributions; the files counted are
every module of every plugin distribution this tree carries.

    PYTHONPATH=src python3 scripts/report_benchmark_code.py
"""
from __future__ import annotations

import argparse
import ast
import collections
import importlib.util
from pathlib import Path

import multivac_rsi  # noqa: F401 -- puts this tree's plugin distributions on sys.path
from multivac_rsi.plugin_reference import installed
from multivac_rsi.plugin_trees import _package_roots, plugin_trees
from multivac_rsi.snapshot_metadata import parse_tables

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src"
GROUP = "multivac_rsi.task_evaluations"
#: Evaluation adapters a plugin registers for an evaluation group to drive.
ADAPTER_GROUP = "multivac_rsi.evaluation_adapters"


def _evaluation_plugin_sources(root: Path) -> list[Path]:
    """Import roots of evaluation plugin distributions (excluding runtime/backend-only plugins)."""
    roots: list[Path] = []
    for plugin in plugin_trees(root):
        pyproject = plugin / "pyproject.toml"
        tables = parse_tables(pyproject.read_text(encoding="utf-8"))
        ep_groups = {
            path[2]
            for path in tables
            if len(path) == 3 and path[:2] == ("project", "entry-points")
        }
        # Support-only packages declare no entry points; evaluation packages declare
        # task_evaluations or evaluation_adapters. Runtime/backend-only distributions
        # declare only non-evaluation entry points and are skipped here.
        if ep_groups and not (ep_groups & {GROUP, ADAPTER_GROUP}):
            continue
        for rel in _package_roots(pyproject):
            candidate = plugin / rel
            if candidate.is_dir():
                roots.append(candidate)
    return roots


#: Where modules are imported from: the core's ``src`` and evaluation plugin distributions' roots.
SOURCES = (SOURCE, *_evaluation_plugin_sources(ROOT))
PLUGIN_SOURCES = SOURCES[1:]


def _selection_report():
    spec = importlib.util.spec_from_file_location(
        "multivac_rsi_plugin_selection_report", ROOT / "scripts/report_plugin_selection.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def module_name(path: Path) -> str:
    for source in SOURCES:
        if path.is_relative_to(source):
            parts = list(path.relative_to(source).with_suffix("").parts)
            break
    else:
        if path.is_relative_to(ROOT / "examples"):
            # A task package's own code is under no source root. Its relative
            # imports are its package's business and reach nothing counted
            # here, so a name that cannot collide with a module is enough.
            parts = ["examples", *path.relative_to(ROOT / "examples").with_suffix("").parts]
        else:
            raise ValueError("not under a source root: %s" % path)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def plugin_files() -> list[Path]:
    """Every module of every plugin distribution this tree carries, ``__init__.py`` aside."""
    return sorted(path for source in PLUGIN_SOURCES for path in source.rglob("*.py")
                  if not path.name.startswith("__") and "__pycache__" not in path.parts)


def _packages() -> set[str]:
    return {"multivac_rsi"} | {entry.name for source in PLUGIN_SOURCES for entry in source.iterdir()
                          if (entry / "__init__.py").is_file()}


def imports(path: Path, packages: set[str]) -> set[str]:
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except (OSError, SyntaxError):
        return set()
    package = module_name(path).rpartition(".")[0]
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names if alias.name.partition(".")[0] in packages)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = package
                for _ in range(node.level - 1):
                    base = base.rpartition(".")[0]
                target = base + ("." + node.module if node.module else "")
            else:
                target = node.module or ""
            if target.partition(".")[0] in packages:
                found.add(target)
                found.update(target + "." + alias.name for alias in node.names)
    return found


def graph() -> tuple[dict[str, set[str]], dict[str, Path]]:
    packages = _packages()
    files = {module_name(path): path for source in SOURCES for path in sorted(source.rglob("*.py"))
             if "__pycache__" not in path.parts}
    return ({name: {t for t in imports(path, packages) if t in files} for name, path in files.items()},
            files)


def reachable(start: str, edges: dict[str, set[str]]) -> set[str]:
    seen, stack = set(), [start]
    while stack:
        current = stack.pop()
        if current in seen or current not in edges:
            continue
        seen.add(current)
        stack.extend(edges[current])
    return seen


def attribute() -> dict[str, set[str]]:
    """plugin module -> the evaluations that reach it, by import or by name."""
    edges, files = graph()
    # An evaluation and the adapter of the same name (``lm-eval`` and
    # ``lm_eval``) are one plugin, as the selection report spells them.
    # A module several plugins register from (one distribution's table of
    # adapter registrations) is a registry, not a holder of any one of them: it
    # names every adapter module, so it may not claim them all for each. Such a
    # registration names the module it registers as ``module``; what that
    # module reaches is what the adapter reaches.
    reach: dict[str, set[str]] = {}
    registered: dict[str, set[str]] = collections.defaultdict(set)
    for group in (GROUP, ADAPTER_GROUP):
        for entry in installed(group):
            name = entry.name.replace("_", "-")
            module = entry.value.partition(":")[0].strip()
            registered[module].add(name)
            found = reachable(module, edges)
            target = getattr(entry.load(), "module", None) if group == ADAPTER_GROUP else None
            if isinstance(target, str):
                # The registry itself, then only what its adapter's module reaches.
                package = module.rpartition(".")[0]
                found = {module} | reachable(target if "." in target else package + "." + target, edges)
            reach[name] = reach.get(name, set()) | found
    registries = {module for module, names in registered.items() if len(names) > 1}
    modules = {module_name(path): path for path in plugin_files()}
    owners: dict[str, set[str]] = collections.defaultdict(set)
    for evaluation, reached in reach.items():
        for name in reached & set(modules):
            owners[name].add(evaluation)

    # A worker-side module is shipped by name rather than imported, so follow
    # those names too -- but only a reference that really names the module: a
    # bare substring claimed solver_checker for eight evaluations at once.
    texts = {name: path.read_text(encoding="utf-8", errors="ignore")
             for name, path in files.items()}
    changed = True
    while changed:
        changed = False
        for name in modules:
            package, _dot, stem = name.rpartition(".")
            needles = (stem + ".py", name, '"' + stem + '"', "'" + stem + "'")
            for evaluation in list(reach):
                if evaluation in owners[name]:
                    continue
                # Only plugin modules may claim one, and no registry. Platform
                # modules every evaluation reaches mention these names too:
                # eval_config.py quotes "solver_checker", which once handed
                # that module to all eight evaluations at once.
                holders = {holder for holder in (reach[evaluation] | owners[name]) - {name}
                           if holder in modules and holder not in registries}
                if any(needle in texts.get(holder, "")
                       for holder in holders for needle in needles):
                    owners[name].add(evaluation)
                    reach[evaluation] = reach[evaluation] | {name}
                    changed = True
    return owners


#: Where a task package keeps the evaluation code it carries itself.
PACKAGES = ROOT / "examples/task_packages"


def package_importers() -> dict[str, set[str]]:
    """plugin module -> the task packages whose own code imports it.

    A task package may carry its own evaluation (``package:adapters:...``) and
    that code may import a plugin distribution: the serving of a weights
    candidate is one implementation in
    ``multivac_rsi_evals_harness_support.served_weights``, and the packages that
    score weights import it. No entry point reaches such a module, so without
    this pass the report would say nothing names it -- with the package's own
    import sitting in ``examples/`` where the sentence claims to have looked.

    Imports only, by syntax tree. A string that merely contains the module's
    name is what the name-following pass above is for, and it is what once
    claimed one module for eight evaluations at once.
    """
    packages = _packages()
    modules = set(module_name(path) for path in plugin_files())
    found: dict[str, set[str]] = collections.defaultdict(set)
    if not PACKAGES.is_dir():
        return found
    for path in sorted(PACKAGES.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        package = path.relative_to(PACKAGES).parts[0]
        for target in imports(path, packages):
            if target in modules:
                found[target].add(package)
    return found


def lines(path: Path) -> int:
    return len(path.read_text(encoding="utf-8", errors="ignore").splitlines())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--detail", action="store_true")
    options = parser.parse_args(argv)

    owners = attribute()
    selection = _selection_report()
    chosen = selection.selections()
    backends = {module_name(path): path for path in plugin_files()}

    movable: dict[str, list[tuple[str, int]]] = collections.defaultdict(list)
    shared: list[tuple[str, int, str]] = []
    orphan: list[tuple[str, int]] = []
    for name, path in sorted(backends.items()):
        count, who = lines(path), owners.get(name, set())
        if not who:
            orphan.append((name, count))
        elif len(who) > 1:
            shared.append((name, count, "%d evaluations" % len(who)))
        else:
            evaluation = next(iter(who))
            packages, configurations = selection.owners(evaluation, chosen)
            if max(len(packages), len(configurations)) > 1:
                shared.append((name, count, "%s, selected by %d packages and %d configurations"
                                 % (evaluation, len(packages), len(configurations))))
            else:
                movable[evaluation].append((name, count))

    print("one benchmark's code -- one evaluation reaches it and one benchmark selects that:")
    for evaluation in sorted(movable):
        total = sum(count for _n, count in movable[evaluation])
        print("  %-26s %2d files %5d lines" % (evaluation, len(movable[evaluation]), total))
        if options.detail:
            for name, count in movable[evaluation]:
                print("      %-50s %4d" % (name.rpartition(".")[2], count))
    print("  -> %d files, %d lines, each movable further into one task package once"
          " that benchmark's own run can prove it"
          % (sum(len(rows) for rows in movable.values()),
             sum(count for rows in movable.values() for _n, count in rows)))

    print("\nshared -- several evaluations or benchmarks reach it, so it stays in a plugin distribution:")
    for name, count, why in shared:
        print("  %-40s %4d lines  (%s)" % (name.rpartition(".")[2], count, why))
    print("  -> %d files, %d lines" % (len(shared), sum(c for _n, c, _w in shared)))

    bound: list[tuple[str, int, str]] = []
    unnamed: list[tuple[str, int]] = []
    imported_by_package: list[tuple[str, int, str]] = []
    by_package = package_importers()
    for name, count in orphan:
        stem = name.rpartition(".")[2]
        chose = sorted(selection.users(stem, chosen))
        if by_package.get(name):
            # The packages that carry their own evaluation code and import it.
            imported_by_package.append((stem, count, " ".join(sorted(by_package[name]))))
        elif chose:
            # A host binding a configuration names directly, with
            # `score_backend`, is selected without any evaluation importing it
            # -- reachability alone would call this dead.
            where = " ".join(Path(user).parts[2]
                             if len(Path(user).parts) > 2 and Path(user).parts[1] == "task_packages"
                             else Path(user).name for user in chose[:2])
            bound.append((stem, count, where))
        else:
            unnamed.append((stem, count))

    if imported_by_package:
        print("\nno evaluation entry point reaches it, but a task package's own evaluation code"
              " imports it:")
        for stem, count, where in imported_by_package:
            print("  %-40s %4d lines  %s" % (stem, count, where))
        print("  -> %d files, %d lines" % (len(imported_by_package),
                                           sum(c for _s, c, _w in imported_by_package)))
    if bound:
        print("\nno evaluation reaches it, but a configuration selects it by name:")
        for stem, count, where in bound:
            print("  %-40s %4d lines  %s" % (stem, count, where))
        print("  -> %d files, %d lines" % (len(bound), sum(c for _s, c, _w in bound)))
    if unnamed:
        print("\nnothing reaches it and nothing in src/, plugins/ or examples/ names it:")
        for stem, count in unnamed:
            print("  %-40s %4d lines" % (stem, count))
        print("  -> %d files, %d lines" % (len(unnamed), sum(c for _s, c in unnamed)))

    # The buckets once accounted for 34 of 35 files and said nothing, so they
    # reconcile against the directory now.
    counted = (sum(len(rows) for rows in movable.values()) + len(shared)
               + len(bound) + len(unnamed) + len(imported_by_package))
    counted_lines = (sum(count for rows in movable.values() for _n, count in rows)
                     + sum(c for _n, c, _w in shared)
                     + sum(c for _s, c, _w in bound) + sum(c for _s, c in unnamed)
                     + sum(c for _s, c, _w in imported_by_package))
    present = plugin_files()
    print("\n%d of %d files and %d of %d lines accounted for (excluding __init__.py)"
          % (counted, len(present), counted_lines, sum(lines(p) for p in present)))
    if counted != len(present) or counted_lines != sum(lines(p) for p in present):
        print("  MISMATCH -- a file falls through the buckets")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
