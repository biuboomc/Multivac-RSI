"""How much of the platform is one benchmark's code?

`score_backends/` holds 36 unrelated benchmarks, and the plan is to move what
belongs to a single benchmark into that benchmark's task package. Reading the
import graph alone is not enough: a worker-side module is named as a *string*
by the evaluation that ships it, not imported, so a second pass follows those
names. And "reached by one evaluation" is not the same as movable — an
evaluation that fifteen configurations select is a platform capability, so this
joins the attribution with what the shipped configurations actually choose.

    PYTHONPATH=src python3 scripts/report_benchmark_code.py
"""
from __future__ import annotations

import argparse
import ast
import collections
import importlib.util
from pathlib import Path

from rsiplat.plugin_reference import installed

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src"
BACKENDS = SOURCE / "rsiplat/score_backends"
GROUP = "rsiplat.task_evaluations"


def _selection_report():
    spec = importlib.util.spec_from_file_location(
        "rsiplat_plugin_selection_report", ROOT / "scripts/report_plugin_selection.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def module_name(path: Path) -> str:
    parts = list(path.relative_to(SOURCE).with_suffix("").parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def imports(path: Path) -> set[str]:
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except (OSError, SyntaxError):
        return set()
    package = module_name(path).rpartition(".")[0]
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names if alias.name.startswith("rsiplat"))
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = package
                for _ in range(node.level - 1):
                    base = base.rpartition(".")[0]
                target = base + ("." + node.module if node.module else "")
            else:
                target = node.module or ""
            if target.startswith("rsiplat"):
                found.add(target)
                found.update(target + "." + alias.name for alias in node.names)
    return found


def graph() -> tuple[dict[str, set[str]], dict[str, Path]]:
    files = {module_name(path): path for path in sorted(SOURCE.rglob("*.py"))}
    return ({name: {t for t in imports(path) if t in files} for name, path in files.items()},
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
    """score_backends module -> the evaluations that reach it, by import or by name."""
    edges, files = graph()
    reach = {entry.name: reachable(entry.value.partition(":")[0], edges)
             for entry in installed(GROUP)}
    backends = {module_name(path): path for path in sorted(BACKENDS.glob("*.py"))
                if not path.name.startswith("__")}
    owners: dict[str, set[str]] = collections.defaultdict(set)
    for evaluation, modules in reach.items():
        for name in modules & set(backends):
            owners[name].add(evaluation)

    # A worker-side module is shipped by name rather than imported, so follow
    # those names too -- but only a reference that really names the module: a
    # bare substring claimed solver_checker for eight evaluations at once.
    texts = {name: path.read_text(encoding="utf-8", errors="ignore")
             for name, path in files.items()}
    changed = True
    while changed:
        changed = False
        for name in backends:
            stem = name.rpartition(".")[2]
            needles = (stem + ".py", "score_backends." + stem, '"' + stem + '"',
                       "'" + stem + "'")
            for evaluation in list(reach):
                if evaluation in owners[name]:
                    continue
                # Only the benchmark's own modules may claim one. Platform
                # modules every evaluation reaches mention these names too:
                # eval_config.py quotes "solver_checker", which once handed
                # that module to all eight evaluations at once.
                holders = {holder for holder in (reach[evaluation] | owners[name]) - {name}
                           if ".score_backends." in holder or ".task_evaluations." in holder}
                if any(needle in texts.get(holder, "")
                       for holder in holders for needle in needles):
                    owners[name].add(evaluation)
                    reach[evaluation] = reach[evaluation] | {name}
                    changed = True
    return owners


def lines(path: Path) -> int:
    return len(path.read_text(encoding="utf-8", errors="ignore").splitlines())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--detail", action="store_true")
    options = parser.parse_args(argv)

    owners = attribute()
    selection = _selection_report()
    chosen = selection.selections()
    backends = {module_name(path): path for path in sorted(BACKENDS.glob("*.py"))
                if not path.name.startswith("__")}

    movable: dict[str, list[tuple[str, int]]] = collections.defaultdict(list)
    platform: list[tuple[str, int, str]] = []
    orphan: list[tuple[str, int]] = []
    for name, path in sorted(backends.items()):
        count, who = lines(path), owners.get(name, set())
        if not who:
            orphan.append((name, count))
        elif len(who) > 1:
            platform.append((name, count, "%d evaluations" % len(who)))
        else:
            evaluation = next(iter(who))
            packages, configurations = selection.owners(evaluation, chosen)
            if max(len(packages), len(configurations)) > 1:
                platform.append((name, count, "%s, selected by %d packages and %d configurations"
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
    print("  -> %d files, %d lines, each movable into one task package once that"
          " benchmark's own run can prove it"
          % (sum(len(rows) for rows in movable.values()),
             sum(count for rows in movable.values() for _n, count in rows)))

    print("\nplatform -- shared, so it stays:")
    for name, count, why in platform:
        print("  %-40s %4d lines  (%s)" % (name.rpartition(".")[2], count, why))
    print("  -> %d files, %d lines" % (len(platform), sum(c for _n, c, _w in platform)))

    bound: list[tuple[str, int, str]] = []
    unnamed: list[tuple[str, int]] = []
    for name, count in orphan:
        stem = name.rpartition(".")[2]
        chose = sorted(selection.users(stem, chosen))
        if chose:
            # A host binding a configuration names directly, with
            # `score_backend`, is selected without any evaluation importing it
            # -- reachability alone would call this dead.
            where = " ".join(Path(user).parts[2]
                             if len(Path(user).parts) > 2 and Path(user).parts[1] == "task_packages"
                             else Path(user).name for user in chose[:2])
            bound.append((stem, count, where))
        else:
            unnamed.append((stem, count))

    if bound:
        print("\nno evaluation reaches it, but a configuration selects it by name:")
        for stem, count, where in bound:
            print("  %-40s %4d lines  %s" % (stem, count, where))
        print("  -> %d files, %d lines" % (len(bound), sum(c for _s, c, _w in bound)))
    if unnamed:
        print("\nnothing reaches it and nothing in src/ or examples/ names it:")
        for stem, count in unnamed:
            print("  %-40s %4d lines" % (stem, count))
        print("  -> %d files, %d lines" % (len(unnamed), sum(c for _s, c in unnamed)))

    # The buckets once accounted for 34 of 35 files and said nothing, so they
    # reconcile against the directory now.
    counted = (sum(len(rows) for rows in movable.values()) + len(platform)
               + len(bound) + len(unnamed))
    counted_lines = (sum(count for rows in movable.values() for _n, count in rows)
                     + sum(c for _n, c, _w in platform)
                     + sum(c for _s, c, _w in bound) + sum(c for _s, c in unnamed))
    present = sorted(p for p in BACKENDS.glob("*.py") if not p.name.startswith("__"))
    print("\n%d of %d files and %d of %d lines accounted for (excluding __init__.py)"
          % (counted, len(present), counted_lines, sum(lines(p) for p in present)))
    if counted != len(present) or counted_lines != sum(lines(p) for p in present):
        print("  MISMATCH -- a file falls through the buckets")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
