"""Which registered plugins do the shipped configurations actually select?

No evaluation is the platform's; the answer decides which plugin code serves
many benchmarks and which serves one. Run it from a checkout:

    PYTHONPATH=src python3 scripts/report_plugin_selection.py
"""
from __future__ import annotations

import argparse
import collections
import json
import re
from pathlib import Path

from multivac_rsi.plugin_reference import installed

ROOT = Path(__file__).resolve().parents[1]
#: Where a shipped configuration can select a plugin by name.
CONFIG_ROOTS = ("examples/run_configs", "examples/task_packages", "examples/config_fragments",
                "examples/minimal_agent_loop")
#: A single name is chosen by one of these keys, plus any `*_plugin`. Guessing
#: this list was wrong twice -- `bounds_plugin` made three live plugins look
#: unselected, and `score_backend` hid a whole benchmark binding -- so it was
#: enumerated by asking which keys in the shipped configurations actually hold a
#: registered plugin name or a plugin backend module name. `path`, `suite`,
#: `id`, `condition_label`, `config_id` and `job_prefix` also matched, every
#: time because a label or a path happened to read "layer"; they are not
#: selections and are left out.
NAME_KEYS = ("plugin", "backend", "score_backend", "adapter", "eval_profile")
#: Several names are chosen by one of these.
LIST_KEYS = ("plugins", "runtime_plugins", "compute_plugins", "evaluation_plugins", "task_setup_plugins",
             "driver_service_plugins", "driver_bound_plugins", "adapter_plugins")
#: The groups worth reporting: these are the ones a benchmark plugs into.
GROUPS = ("multivac_rsi.task_evaluations", "multivac_rsi.task_setups", "multivac_rsi.driver_services",
          "multivac_rsi.driver_bounds", "multivac_rsi.runtimes", "multivac_rsi.backends", "multivac_rsi.adapters")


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


def spellings(name: str) -> tuple[str, ...]:
    """A plugin is spelled with hyphens as an entry point and with underscores
    as a module, and configurations use both: `plugin: solver-checker` and
    `adapter: solver_checker` select the same thing."""
    return tuple(dict.fromkeys((name, name.replace("-", "_"), name.replace("_", "-"))))


def users(name: str, chosen: dict[str, set[str]] | None = None,
          root: Path = ROOT) -> set[str]:
    """Every configuration file that selects this plugin, under either spelling."""
    chosen = selections(root) if chosen is None else chosen
    found: set[str] = set()
    for spelling in spellings(name):
        found |= chosen.get(spelling, set())
    return found


def owners(name: str, chosen: dict[str, set[str]] | None = None,
           root: Path = ROOT) -> tuple[set[str], set[str]]:
    """(task packages, standalone configurations) that select this plugin.

    Files are the wrong unit: `godel_gpqa_drop` names its evaluation in four of
    its own files, which counted as four users and made a single benchmark's
    code look shared. A benchmark is a task package, or a run configuration
    that belongs to no package.
    """
    packages: set[str] = set()
    configurations: set[str] = set()
    for relative in users(name, chosen, root):
        parts = Path(relative).parts
        if len(parts) > 2 and parts[1] == "task_packages":
            packages.add(parts[2])
        else:
            configurations.add(parts[-1])
    return packages, configurations


def is_shared(name: str, chosen: dict[str, set[str]] | None = None,
              root: Path = ROOT) -> bool:
    """More than one benchmark selects it, so it is a platform capability."""
    packages, configurations = owners(name, chosen, root)
    return max(len(packages), len(configurations)) > 1


def report(root: Path = ROOT) -> list[tuple[str, str, int, int, list[str]]]:
    chosen = selections(root)
    rows: list[tuple[str, str, int, int, list[str]]] = []
    for group in GROUPS:
        for entry in sorted(installed(group), key=lambda item: item.name):
            packages, configurations = owners(entry.name, chosen, root)
            rows.append((group, entry.name, len(packages), len(configurations),
                         sorted(packages) + sorted(configurations)))
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", action="append", help="limit to one plugin group")
    parser.add_argument("--unused", action="store_true", help="only entries nothing selects")
    options = parser.parse_args(argv)
    wanted = set(options.group or GROUPS)
    for group, name, packages, configurations, chose in report():
        total = max(packages, configurations)
        if group not in wanted or (options.unused and total):
            continue
        shape = ("shared" if total > 1
                 else ("one benchmark" if total else "NOTHING SELECTS IT"))
        print("%-26s %-26s packages=%-2d configs=%-2d %-14s %s"
              % (group.rpartition(".")[2], name, packages, configurations, shape,
                 " ".join(Path(user).name for user in chose[:3])))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
