"""Every shipped OSWorld configuration's (concurrency, delivery) pair is one the
package's own validator accepts.

The pair is refused at ``bind_worker``, which happens when the Agent's worker is
ready -- after a card is leased, the 27B is served and, under a layer, after both
layers' services are up. Measured on 2026-11-23: a two-layer smoke reached that
point 28 minutes and 0.9 card-hours in, and died there. The launch check cannot
see it, because it does not bind the evaluation.

The validator is imported from the package rather than restated here, so this
test cannot drift from the rule it pins.
"""
import json
from pathlib import Path, PurePosixPath

import pytest

ROOT = Path(__file__).parents[1]
CONFIGS = ROOT / "examples/run_configs"
ADAPTERS = ROOT / "examples/task_packages/osworld_harness/adapters"


def _concurrency_option():
    """The package's own validator, imported the way its sibling tests import it."""
    import importlib
    module = importlib.import_module("examples.task_packages.osworld_harness.adapters.evaluation")
    return module.concurrency_option


#: Scoped to this package's own consumers. The same pair is refused for any
#: package whose evaluation uses this validator -- measured on 2026-11-23, the
#: two ``wildclawbench_openclaw`` "full" configurations fail it too -- but a
#: test shipped beside this package pins this package's configurations, and
#: that package's own sweep is its line's to write.
PACKAGE = "osworld_harness"


def _pairs():
    """(name, concurrency, driver_transport) for every config of this package."""
    out = []
    for path in sorted(CONFIGS.glob("*.json")):
        raw = json.loads(path.read_text(encoding="utf-8"))
        if PurePosixPath(str(raw.get("package") or "")).name != PACKAGE:
            continue
        options = (((raw.get("task_setup") or {}).get("options") or {})
                   .get("evaluation") or {}).get("options") or {}
        transport = options.get("driver_transport")
        if not isinstance(transport, dict):
            continue
        if "concurrency" not in options and "delivery" not in transport:
            continue
        out.append((path.name, options.get("concurrency"), transport))
    return out


def test_the_sweep_sees_the_configurations_it_is_for():
    """Non-vacuity: the OSWorld profiles are in it, including the two 27B ones."""
    names = {name for name, _, _ in _pairs()}
    assert {"self_osworld_harness_27b.json", "self_osworld_weights_27b.json"} <= names
    assert len(names) >= 4


@pytest.mark.parametrize("name,concurrency,transport", _pairs(),
                         ids=[row[0] for row in _pairs()])
def test_every_shipped_osworld_pair_is_one_the_package_accepts(name, concurrency, transport):
    _concurrency_option()(concurrency, transport=transport)
