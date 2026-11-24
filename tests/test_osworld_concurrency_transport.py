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


#: Scoped to this package's own consumers, because the rule is this package's
#: own and not a property of the pair. Measured 2026-11-24:
#: ``wildclawbench_openclaw`` has a ``concurrency_option`` of its own whose
#: signature takes the value alone and no transport, and it returns 4 for both
#: of its "full" configurations, which declare ``concurrency: 4`` beside
#: ``delivery: "shared_file"``. Its own docstring says why that pair is fine
#: there: each unit gets its own lease, its own Host-shared mount and its own
#: scoped endpoint on it, so there is one bridge per unit rather than one
#: bridge for the round.
#:
#: An earlier version of this comment said those two configurations fail this
#: rule too. They do not, and the mistake is worth keeping written down: the
#: claim came from running *this* package's validator over them, which does
#: refuse the pair -- but it is not the validator that binds them, so its
#: refusal said nothing about those runs. Read the other way round it would
#: send someone to "fix" two correct configurations, or to build that
#: package's sweep out of this package's rule.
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
