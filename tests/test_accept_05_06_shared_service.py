"""Acceptance rows 5 and 6: one model service for the whole stack.

The platform half of this is :mod:`multivac_rsi.managed_driver` and the
``served_driver`` field; nothing in it turns on unless a configuration asks,
because the operator wanted sharing to be an option rather than the behaviour.
These four configurations are the ones that ask, so the asking is pinned here:
a run that silently kept its own service would hold a second card for the whole
evaluation and still pass every other test in this repository.

Read as raw JSON, with no site profile and no binding, so this says what the
shipped file declares rather than what one machine resolves it to.
"""
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
CONFIGS = ROOT / "examples/run_configs"

#: The four that share, and the ceiling each hands its lower run. One rule for
#: all four rather than four numbers picked one at a time:
#:
#:     a smoke gets its lower run's measured peak; a formal run gets that peak
#:     plus one card.
#:
#: A smoke is bounded on purpose. The allowance it was let out under is two
#: cards for the whole stack, and at the peak exactly the stack's ceiling is 1
#: above plus the carve below -- so the carve *is* the bound, and a card of
#: headroom here would allow a third card nobody authorised. Being refused
#: mid-smoke is cheap and says something. A formal run is the other way round:
#: the ceiling only ever refuses, never reduces demand, so a card of headroom
#: costs nothing and keeps a long run from dying at its nth lease.
#:
#: The peaks, measured at ``e6346596`` with the evaluation plugin built, served
#: from above (holding its own service adds the managed Driver's card to each):
#:
#: * ``self_osworld_harness_27b``: ``held []``, ``on_demand []``,
#:   ``evaluation [the target model served for one round, 1 GPU]`` -> 1
#: * ``self_osworld_weights_27b``: ``held []``, ``on_demand [a training lease
#:   (trl), 1 GPU]``, ``evaluation [the candidate's weights served for one
#:   round, 1 GPU]`` -> 2
#:
#: The second is a sum, and the two leases in it cannot actually be open
#: together: a candidate's provenance is checked against a *released* GPU
#: training receipt before a card is leased to serve it
#: (``training_action.py`` require_gpu, ``final_state == 'RELEASED'``). So that
#: run's peak at run time is 1 and the 2 is the upper bound a check can
#: certify. The carve is set from what a check can certify, because a ceiling
#: under the declared sum is refused before launch.
SHARING = {
    "accept_05_osworld_layer2_weights_qwen27b_dsh.json": 3,
    "smoke_accept_05_osworld_layer2_weights_qwen27b_dsh.json": 2,
    "accept_06_osworld_layer2_harness_qwen27b_dsh.json": 2,
    "smoke_accept_06_osworld_layer2_harness_qwen27b_dsh.json": 1,
}

#: The lower run each of them starts, for the coupling below.
LOWER = {"accept_05_osworld_layer2_weights_qwen27b_dsh.json": "self_osworld_weights_27b.json",
         "smoke_accept_05_osworld_layer2_weights_qwen27b_dsh.json": "self_osworld_weights_27b.json",
         "accept_06_osworld_layer2_harness_qwen27b_dsh.json": "self_osworld_harness_27b.json",
         "smoke_accept_06_osworld_layer2_harness_qwen27b_dsh.json": "self_osworld_harness_27b.json"}


def _config(name):
    return json.loads((CONFIGS / name).read_text(encoding="utf-8"))


@pytest.mark.parametrize("name", sorted(SHARING))
def test_the_two_acceptance_stacks_ask_for_one_shared_service(name):
    """Without the declaration the lower run starts a service of its own."""
    raw = _config(name)
    service = raw["driver_service"]
    assert service.get("shared_with_lower_layers") is True, (
        name + " does not ask for sharing, so its lower run holds a second card")
    # The run still configures the service it will hold: sharing hands an
    # endpoint down, it does not move where the service is declared.
    assert service["options"].get("model_source"), name


@pytest.mark.parametrize("name", sorted(SHARING))
def test_the_ceiling_each_stack_hands_its_lower_run(name):
    """The carve, which is the lower run's ceiling at the gateway."""
    raw = _config(name)
    evaluation = raw["task_setup"]["options"]["evaluation"]
    assert evaluation["plugin"] == "layer", name
    budget = evaluation["options"]["budget"]
    assert budget["max_concurrent_gpus"] == SHARING[name], name
    assert budget["max_gpu_per_lease"] == 1, name
    # The run's own ceiling, untouched by any of this: one card for the service
    # it holds, which is the card the runs below it now use.
    assert raw["task_setup"]["options"]["overrides"]["budget"]["max_concurrent_gpus"] == 1, name


def test_the_rule_the_four_ceilings_come_from():
    """The rule itself, asserted apart from the table it produced.

    A table of four numbers lets any one of them drift into another's value
    with nothing recording which was meant -- which is how this field has
    already been set wrong twice. So the two halves of the rule are assertions:
    a smoke is bounded at the allowance it was let out under, and a formal run
    carries exactly one card more than its smoke.
    """
    def carve(raw):
        return raw["task_setup"]["options"]["evaluation"]["options"]["budget"]["max_concurrent_gpus"]
    def own(raw):
        return raw["task_setup"]["options"]["overrides"]["budget"]["max_concurrent_gpus"]
    rows = {"06": ("smoke_accept_06_osworld_layer2_harness_qwen27b_dsh.json",
                   "accept_06_osworld_layer2_harness_qwen27b_dsh.json"),
            "05": ("smoke_accept_05_osworld_layer2_weights_qwen27b_dsh.json",
                   "accept_05_osworld_layer2_weights_qwen27b_dsh.json")}
    smoke_06, _formal_06 = (_config(name) for name in rows["06"])
    # The stack's whole ceiling for the smoke that is going to run: what the
    # layer holds plus what it allows below, against the allowance it was let
    # out under.
    assert own(smoke_06) + carve(smoke_06) == 2, (
        "the smoke must not be allowed past the two cards it was let out under")
    for row, (smoke_name, formal_name) in rows.items():
        smoke, formal = _config(smoke_name), _config(formal_name)
        assert carve(formal) == carve(smoke) + 1, (
            "row %s breaks the rule: one card of headroom for a formal run and none for a smoke."
            " A ceiling only ever refuses, so headroom costs no cards on a long run, while on a"
            " smoke it would allow a card past its allowance" % row)
        assert own(smoke) == own(formal) == 1, row


def _keys(value, name: str):
    """Every place a key appears anywhere in a document."""
    if isinstance(value, dict):
        for key, item in value.items():
            if key == name:
                yield item
            yield from _keys(item, name)
    elif isinstance(value, list):
        for item in value:
            yield from _keys(item, name)


@pytest.mark.parametrize("name", sorted(SHARING))
def test_the_ceilings_rest_on_one_evaluation_at_a_time(name):
    """The default holding the ceilings up, pinned where the ceilings are.

    The gateway's two allowances -- a deploy handing over to a deploy may hold
    two cards, and a 1-GPU scoring lease may sit one past the ceiling -- are
    what let a carve sit at its run's measured peak at all. Both are for a
    single lease, so ``check_gpu_demand`` states plainly that with ``parallel``
    above 1 *neither* applies: "At 1 every number and message is what it was."

    ``parallel`` is ``max_parallel_evaluations`` off the evaluation plugin, or
    1. None of these configurations sets it and the OSWorld plugins take no
    such option, which is the only reason it is 1. Raise it and both allowances
    vanish at once, and a ceiling sitting on a measured peak turns brittle with
    nothing else saying so -- which is what this is here to say.
    """
    for document, where in ((_config(name), name), (_config(LOWER[name]), LOWER[name])):
        asked = [value for value in _keys(document, "max_parallel_evaluations")]
        assert asked in ([], [1]), (
            "%s now asks for %r evaluations at once. Both gateway allowances are for a single"
            " lease and neither applies above 1, so the carve in SHARING was computed under an"
            " assumption that no longer holds: re-measure the lower run's peak before raising"
            " this." % (where, asked))


def test_a_shared_service_is_not_the_default():
    """The operator asked for an option, so the other stacks must not have it."""
    asking = []
    for path in sorted(CONFIGS.glob("*.json")):
        service = json.loads(path.read_text(encoding="utf-8")).get("driver_service") or {}
        if service.get("shared_with_lower_layers"):
            asking.append(path.name)
    assert asking == sorted(SHARING), "sharing is opt-in; these are the configurations that opted in"
