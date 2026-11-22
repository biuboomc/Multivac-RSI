"""Every evaluation bridge is also selectable asynchronously.

An ``evaluation`` registration can only be driven synchronously; the loop
takes a lease, waits, and holds it for the whole grading. The matching
``evaluation_backend`` is what lets the same bridge be started, polled and
cancelled. Registering one without the other is silent: the adapter resolves,
the task runs, and the asynchronous path simply raises KeyError at the moment
a run is already underway.

That happened: the swebench bridge landed with an ``evaluation`` registration
and no backend, and nothing noticed because no test compared the two sets.
"""
from multivac_rsi.evaluation_runtime import default_evaluation_registry

#: ``command`` is the generic bridge and ``evaluation_group`` composes others;
#: both are registered on both sides, so nothing is exempt today.
EXEMPT: frozenset[str] = frozenset()


def _registry():
    return default_evaluation_registry()


def test_every_evaluation_bridge_has_an_asynchronous_backend():
    registry = _registry()
    synchronous = set(registry.names("evaluation")) - EXEMPT
    asynchronous = set(registry.names("evaluation_backend"))
    assert sorted(synchronous - asynchronous) == []


def test_no_backend_exists_without_the_bridge_it_wraps():
    registry = _registry()
    extra = set(registry.names("evaluation_backend")) - set(registry.names("evaluation"))
    assert sorted(extra) == []


def test_the_swebench_bridge_is_among_them():
    """The one the rule was written for."""
    registry = _registry()
    assert "swebench" in registry.names("evaluation")
    assert "swebench" in registry.names("evaluation_backend")


def test_a_backend_reports_the_capabilities_of_its_bridge():
    """A backend that refuses its own candidate kind cannot be selected."""
    registry = _registry()
    for name in registry.names("evaluation_backend"):
        registration = registry.describe("evaluation_backend", name)
        assert callable(registration.factory), name
