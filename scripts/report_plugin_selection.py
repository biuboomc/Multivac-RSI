"""Which registered plugins do the shipped configurations actually select?

The answer decides what is platform capability and what is one benchmark's code
sitting in the platform. Run it from a checkout:

    PYTHONPATH=src python3 scripts/report_plugin_selection.py
"""
from __future__ import annotations

import argparse
import collections
import json
import re
from pathlib import Path

from rsiplat.plugin_reference import installed

ROOT = Path(__file__).resolve().parents[1]
#: Where a shipped configuration can select a plugin by name.
CONFIG_ROOTS = ("examples/run_configs", "examples/task_packages", "examples/config_fragments",
                "examples/minimal_agent_loop")
#: A single name is chosen by one of these keys; `bounds_plugin` is why the
#: first version of this script reported three live plugins as unselected.
NAME_KEYS = ("plugin", "backend")
#: Several names are chosen by one of these.
LIST_KEYS = ("plugins", "compute_plugins", "evaluation_plugins", "task_setup_plugins",
             "driver_service_plugins", "driver_bound_plugins", "adapter_plugins")
#: The groups worth reporting: these are the ones a benchmark plugs into.
GROUPS = ("rsiplat.task_evaluations", "rsiplat.task_setups", "rsiplat.driver_services",
          "rsiplat.driver_bounds", "rsiplat.backends", "rsiplat.adapters")


def configuration_files(root: Path = ROOT) -> list[Path]:
    found: list[Path] = []
    for folder in CONFIG_ROOTS:
        found.extend(sorted((root / folder).rglob("*.json")))
        found.extend(sorted((root / folder).rglob("*.py")))
    return found


def selected_names(path: Path) -> set[str]:
    """Every name a configuration selects, wherever it says it.

    A single plugin is chosen by `plugin`, `backend` or any `*_plugin` key, and
    several by the list keys above; a bare string anywhere else is not a
    selection. One shipped configuration is assembled in Python, so for a `.py`
    file the same keys are looked for in its source text.
    """
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError:
        return set()
    if path.suffix == ".py":
        return set(re.findall(r"[\"\'](?:[a-z_]*plugin|backend)[\"\']\s*:\s*[\"\']([^\"\']+)[\"\']", raw))
    try:
        loaded = json.loads(raw)
    except ValueError:
        return set()
    names: set[str] = set()

    def add_list(value: object) -> None:
        if isinstance(value, list):
            names.update(item.partition("=")[0].strip()
                         for item in value if isinstance(item, str))
        elif isinstance(value, dict):
            for group in value.values():
                add_list(group)

    def walk(node: object) -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                if isinstance(value, str) and (key in NAME_KEYS or key.endswith("_plugin")):
                    names.add(value.partition("=")[0].strip())
                elif key in LIST_KEYS:
                    add_list(value)
                walk(value)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    walk(loaded)
    return names


def selections(root: Path = ROOT) -> dict[str, set[str]]:
    """name -> the configuration files that select it."""
    found: dict[str, set[str]] = collections.defaultdict(set)
    for path in configuration_files(root):
        for name in selected_names(path):
            found[name].add(str(path.relative_to(root)))
    return found


def report(root: Path = ROOT) -> list[tuple[str, str, int, list[str]]]:
    chosen = selections(root)
    rows: list[tuple[str, str, int, list[str]]] = []
    for group in GROUPS:
        for entry in sorted(installed(group), key=lambda item: item.name):
            users = sorted(chosen.get(entry.name, ()))
            rows.append((group, entry.name, len(users), users))
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", action="append", help="limit to one plugin group")
    parser.add_argument("--unused", action="store_true", help="only entries nothing selects")
    options = parser.parse_args(argv)
    wanted = set(options.group or GROUPS)
    for group, name, count, users in report():
        if group not in wanted or (options.unused and count):
            continue
        shape = "shared" if count > 1 else ("one benchmark" if count == 1 else "NOTHING SELECTS IT")
        print("%-26s %-26s %2d  %-14s %s"
              % (group.rpartition(".")[2], name, count, shape,
                 " ".join(Path(user).name for user in users[:3])))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
