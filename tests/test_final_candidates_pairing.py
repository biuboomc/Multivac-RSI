"""Every shipped configuration whose evaluation pairs its arms lists the
reference arm before ``selected``.

``ConfiguredTaskSetup._paired_reference_label`` refuses the reverse order, and
it is called from ``_fixed_final_protocol`` (configured.py:1881) -- inside the
final protocol, after every attempt has been measured. Measured on 2026-11-23:
``self_osworld_harness_27b.json`` reached that point one hour thirty-six
minutes and 3.57 card-hours into a two-layer smoke, with its one layered beat
complete, and lost the run there. The launch check cannot see it: it binds the
plugin signature but never constructs the evaluation or its final protocol.

Both inputs to the rule are things the launch check already has -- the config's
``final.candidates`` and the plugin class named by ``evaluation.plugin`` -- so
this sweep asks the platform's own predicate the question at collection time.

Repo-wide, unlike tests/test_osworld_concurrency_transport.py, which pins one
package's own validator: this rule lives in the platform's task setup and binds
every package that sets ``paired_reference_required``.
"""
import importlib
import json
from pathlib import Path, PurePosixPath

import pytest

from multivac_rsi.task_setups.configured import ConfiguredTaskSetup

ROOT = Path(__file__).parents[1]
CONFIGS = ROOT / "examples/run_configs"


class _OnlyThePlugin:
    """``_paired_reference_label`` reads ``self.plugin`` and nothing else.

    Calling the platform's own method with this stub keeps the rule in one
    place: restating the index comparison here would leave a copy to drift.
    """

    def __init__(self, plugin):
        self.plugin = plugin


def _plugin_class(package, spec):
    """The class behind ``name=package:adapters:ClassName`` or an installed evaluation EP, or None."""
    from multivac_rsi import plugin_reference

    if "=" in spec:
        body = spec.split("=", 1)[1].strip()
        parts = body.split(":")
        if parts[0] == "package":
            module = importlib.import_module(
                "examples.task_packages.%s.%s" % (package, ".".join(parts[1:-1])))
            return getattr(module, parts[-1])
        return None
    name = spec.strip()
    for ep in plugin_reference.installed("multivac_rsi.task_evaluations"):
        if ep.name == name:
            return ep.load()
    return None


def _declared_finals():
    """(name, plugin class, candidates) for every config that declares both."""
    out = []
    for path in sorted(CONFIGS.glob("*.json")):
        raw = json.loads(path.read_text(encoding="utf-8"))
        package = PurePosixPath(str(raw.get("package") or "")).name
        options = (raw.get("task_setup") or {}).get("options") or {}
        spec = (options.get("evaluation") or {}).get("plugin")
        candidates = (options.get("final") or {}).get("candidates")
        if not (package and spec and isinstance(candidates, list)):
            continue
        plugin = _plugin_class(package, str(spec))
        if plugin is None:
            continue
        out.append((path.name, plugin, candidates))
    return out


def test_the_sweep_sees_the_configurations_the_rule_is_for():
    """Non-vacuity: configs are found, and several really do pair their arms.

    Without the second assertion every configuration could stop declaring
    ``paired_reference_required`` and this file would still pass.
    """
    rows = _declared_finals()
    names = {name for name, _, _ in rows}
    assert {"self_osworld_harness_27b.json", "self_osworld_weights_27b.json"} <= names
    assert len(rows) >= 6
    paired = [name for name, plugin, _ in rows
              if getattr(plugin, "paired_reference_required", False)]
    assert len(paired) >= 4, paired


@pytest.mark.parametrize("name,plugin,candidates", _declared_finals(),
                         ids=[row[0] for row in _declared_finals()])
def test_a_paired_evaluation_measures_its_reference_before_the_candidate(
        name, plugin, candidates):
    ConfiguredTaskSetup._paired_reference_label(_OnlyThePlugin(plugin), candidates)
