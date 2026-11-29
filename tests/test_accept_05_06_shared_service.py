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
    # What each smoke was let out under. Not derived from anything in this
    # repository -- these are what the operator allowed, so they are written
    # down with where they came from:
    #
    # * row 06: two cards for the whole stack.
    # * row 05: three, allowed by the user on 2026-11-26 for this smoke only,
    #   after its stack ceiling was reported as 3. Its *expected* peak is still
    #   2, because the lower run's training lease and its candidate service
    #   cannot be open together, so the ledger reading to watch is 2 and 3 is
    #   the allowance rather than the expectation. A run that really reaches 3
    #   means one of the assumptions behind that 2 has failed.
    allowance = {"06": 2, "05": 3}
    for row, (smoke_name, _formal_name) in rows.items():
        smoke = _config(smoke_name)
        assert own(smoke) + carve(smoke) == allowance[row], (
            "row %s: the stack may hold %d cards (%d above + %d below) while this smoke was let"
            " out under %d. A smoke's carve *is* that bound -- there is nothing else between it"
            " and the gateway." % (row, own(smoke) + carve(smoke), own(smoke), carve(smoke),
                                   allowance[row]))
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


#: What each lower run's declared GPU demand is made of, as its own
#: configuration states it. The peaks in SHARING were read off
#: ``launch_readiness`` once, by hand; these are the parts that reading was
#: made of, so that a configuration which moves one of them cannot leave the
#: old number sitting there looking checked. What this mapping cannot say is
#: that no *new* kind of part appeared -- it names the parts that exist, and a
#: second one of the same kind is read by neither it nor ``_declared_peak``;
#: the test walks the document with ``_keys`` for that half.
PEAK_PARTS = {
    # one target service per round, no training service of its own
    "self_osworld_harness_27b.json": {"serve_gpu": 1, "trains": False},
    # the same, plus the training lease that produces the candidate
    "self_osworld_weights_27b.json": {"serve_gpu": 1, "trains": True},
}


def _declared_peak(lower_name: str) -> int:
    """The lower run's declared GPU peak, derived from its own configuration.

    Not a second copy of ``check_gpu_demand``: it adds up the parts that run
    declares and nothing else -- the service its evaluation serves for a round,
    and a training lease where the run has a training service. The managed
    Driver is deliberately absent, because in these four stacks it is held by
    the layer above and counted there.
    """
    raw = _config(lower_name)
    serve = (raw["task_setup"]["options"]["evaluation"]["options"] or {}).get("serve") or {}
    peak = int(serve.get("gpu", 0))
    if raw.get("training") is not None:
        peak += int(raw["task_setup"]["options"].get("overrides", {})
                    .get("budget", {}).get("max_gpu_per_lease", 1))
    return peak


@pytest.mark.parametrize("name", sorted(SHARING))
def test_the_peak_each_carve_was_set_from_is_still_what_the_lower_run_declares(name):
    """The premise under the rule, which the rule itself cannot see.

    ``test_the_rule_the_four_ceilings_come_from`` pins the relation between a
    row's two ceilings. The number that relation is anchored to is a peak
    somebody measured once and typed in, and a mistyped or outdated peak passes
    that test and is lifted into the formal configuration by it. This reads the
    parts the peak was made of straight off the lower run.
    """
    lower = LOWER[name]
    parts = PEAK_PARTS[lower]
    raw = _config(lower)
    serve = (raw["task_setup"]["options"]["evaluation"]["options"] or {}).get("serve") or {}
    assert int(serve.get("gpu", 0)) == parts["serve_gpu"], (
        "%s now serves %r GPUs for a round, not %r: the peak the carves were set from has moved"
        % (lower, serve.get("gpu"), parts["serve_gpu"]))
    assert (raw.get("training") is not None) is parts["trains"], (
        "%s has %s a training service now: the peak the carves were set from has moved"
        % (lower, "gained" if raw.get("training") is not None else "lost"))
    # Both terms of that sum are read from one fixed path each, so a part that
    # *grows* is invisible to them where a part that *moves* is not: a second
    # ``serve`` (another evaluation, or a second item in a list) would be
    # another card the sum does not count. Measured 2026-11-26: one ``serve``
    # in each lower configuration, and ``training`` present exactly where
    # ``trains`` says. ``_keys`` walks the whole document, so this is the half
    # ``PEAK_PARTS`` cannot state.
    served = list(_keys(raw, "serve"))
    assert len(served) == 1, (
        "%s now declares %d sections named serve. _declared_peak reads one fixed path"
        " (task_setup.options.evaluation.options.serve) and counts that one only, so the"
        " peak the carves were set from is too small by whatever the others serve."
        " Re-measure with the evaluation plugin built" % (lower, len(served)))
    trainings = list(_keys(raw, "training"))
    assert len(trainings) == (1 if parts["trains"] else 0), (
        "%s now declares %d sections named training. _declared_peak adds one term for the"
        " top-level training service and none for any other, so the peak is too small."
        " Re-measure with the evaluation plugin built" % (lower, len(trainings)))
    # And the number itself, from those parts: a smoke carries the peak.
    if name.startswith("smoke_"):
        assert SHARING[name] == _declared_peak(lower), (
            "%s carries carve %d while its lower run declares a peak of %d. Either the carve is"
            " wrong or the lower run changed; re-measure with the evaluation plugin built, do not"
            " adjust one to match the other.\n"
            "Two assumptions are built into that sum, and a change to either makes it too small"
            " while this test stays green, so check them before trusting it:\n"
            "  * a paired base arm shares the candidate's card -- one server, two names, one card"
            " (weights_evaluation.py). A second server for the base arm would be another card.\n"
            "  * a training lease and a serving lease never overlap, because a candidate's"
            " provenance needs a RELEASED training receipt before a card is leased to serve it"
            " (training_action.py) and a tracked command does not hand control back while it runs"
            " (service_execution.py). That orders them inside one round; the pacing *between*"
            " rounds has not been measured, so a round that starts training while the previous"
            " round is still serving would hold two cards and this sum would say one."
            % (name, SHARING[name], _declared_peak(lower)))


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
    """The operator asked for an option, so the other stacks must not have it.

    The universe is every configuration, so the rows that opted in elsewhere
    are named here too, from the file that pins them: the pKa layered rows (#7
    and #8, ``test_pka_layer2_clocks.SHARED_DRIVER_ROWS``), which shares since
    ``pkasmoke08-20261128b`` lost its idle upper card. The carve tables above
    are OSWorld's and stay that way.
    """
    from test_pka_layer2_clocks import SHARED_DRIVER_ROWS
    asking = []
    for path in sorted(CONFIGS.glob("*.json")):
        service = json.loads(path.read_text(encoding="utf-8")).get("driver_service") or {}
        if service.get("shared_with_lower_layers"):
            asking.append(path.name)
    assert asking == sorted(set(SHARING) | SHARED_DRIVER_ROWS), (
        "sharing is opt-in; these are the configurations that opted in")
