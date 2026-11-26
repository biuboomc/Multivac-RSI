"""One model service for a whole layered stack, judged the same way at every depth.

accept05-osworld-1125h and accept06-osworld-1125a each held two deployment
leases for one model: the upper layer's driver service served **8 seconds** of
generation and then held its card for 4 h 43 m, which is 4.88 of that run's 9.93
card-hours. The cluster stopped the idle pod from outside after about four hours
and the run could not finish. Sharing one service across the stack is what
removes that card; this file is the configuration half of it.

A layer is the same loop with another loop above one of its nodes, so "what
will this run serve" is a property of a run and not a rule about parents and
children: :meth:`RunConfig.served_models` answers it at any depth, and a stack
may share one service exactly when the union of that set over the holder and
every run below it is a single element that is not the holder's own promoted
model. The middle layer of a three-layer stack is judged by that one function
in both of its roles, which is what the tests at the end of this file pin.

The switch defaults off, so a configuration that does not name it behaves as it
did to the byte.

The sharpest shape here is the one that must be **refused**: accept05's two
layers both declare ``model: qwen3-8-27b-driver`` over ``chat_completions``, so
comparing the driver alone accepts them -- while the upper service serves the
plain base and the lower serves the self-iteration candidate, base plus the
adapter it is training. Sharing there would take the trained adapter away from
the run whose purpose is to train it, and no amount of card saving is worth
that.
"""
import json
from pathlib import Path

import pytest

from multivac_rsi.run_config import RunConfig, SERVES_OWN_PRODUCT
from test_run_config import setup_config, worker_settings
from test_layer_over_self_iteration import _seed

#: The upper layer of accept05, reduced to what decides what it serves.
SERVICE = {"plugin": "managed-vllm", "options": {"model_source": "/models/base-27b"}}
#: The lower layer of accept05: the same name, the candidate it trains.
CANDIDATE = {"plugin": "managed-vllm",
             "options": {"model_source": "/models/base-27b", "adapter_source": "{self_adapter}"}}


def _config(room: Path, *, service=None, driver=None, lower=None, layers=1) -> Path:
    """A whole run configuration, optionally a layer over ``lower``.

    Written to disk because that is the shape every layered configuration in
    this repository uses: a lower run named by path, not inline.
    """
    room.mkdir(parents=True, exist_ok=True)
    path, raw = setup_config(room)
    if service is not None:
        raw["driver_service"] = service
    if driver is not None:
        raw["agent"] = {**raw["agent"], "driver": {**raw["agent"]["driver"], **driver}}
    if lower is not None:
        raw["task_setup"] = {"plugin": "configured", "options": {
            "evaluation": {"plugin": "layer", "options": {
                "base_config": str(lower), "layers": [{}] * layers}}}}
    path.write_text(json.dumps(raw), encoding="utf-8")
    return path


def _stack(tmp_path, *, shared: bool, depth: int = 2, lower_service=None,
           lower_driver=None, deepest_service=None) -> RunConfig:
    """A stack of ``depth`` configurations, the top one holding the service."""
    below = None
    for level in range(depth, 1, -1):
        service = lower_service if level == 2 else (deepest_service if level == depth else None)
        below = _config(tmp_path / ("l%d" % level), service=service,
                        driver=lower_driver if level == 2 else None, lower=below)
    top = _config(tmp_path / "l1",
                  service={**SERVICE, **({"shared_with_lower_layers": True} if shared else {})},
                  lower=below)
    return RunConfig.load(top)


def _checked(config: RunConfig) -> dict:
    """``findings["layers"]`` after the one-hop check this run makes of the run below."""
    findings: dict = {}
    config._check_lower_run(findings)
    return findings["layers"]


# ------------------------------------------------------- the declaration itself

def test_a_service_shares_nothing_unless_its_configuration_says_so(tmp_path):
    """Default off: a configuration that does not name the key behaves as before."""
    config = _stack(tmp_path, shared=False, lower_service=CANDIDATE)
    assert config.shares_driver_service is False
    # The normalized block does not carry the key at all when it is off, so a
    # configuration that shares nothing serializes exactly as it did before
    # this field existed -- which matters because to_dict() is what a run
    # writes into control/run_config.json and what resume compares against.
    assert "shared_with_lower_layers" not in config.driver_service
    assert "shared_with_lower_layers" not in config.to_dict()["driver_service"]
    # And the accept05 shape below it is not judged at all: nothing is offered
    # to the run below, so there is nothing to compare it against.
    assert config._service_for_lower_runs(None) is None
    # Its own block stays its own business -- it is checked as its own
    # configuration, which refuses this fixture for a reason that has nothing
    # to do with sharing (a managed service needs local_serve and a budgeted
    # transport). That refusal is the one this stack has always had, and the
    # strip below is what takes it away when the service *is* shared.
    with pytest.raises(ValueError, match="managed Driver requires local_serve"):
        config._check_lower_run({})


def test_the_key_is_a_boolean_or_the_configuration_is_refused(tmp_path):
    path = _config(tmp_path / "l1", service={**SERVICE, "shared_with_lower_layers": "yes"})
    with pytest.raises(ValueError, match="shared_with_lower_layers must be a boolean"):
        RunConfig.load(path)


def test_the_key_belongs_to_the_service_not_to_its_plugin_options(tmp_path):
    """It describes this service, so no driver-service plugin has to know it."""
    config = _stack(tmp_path, shared=True)
    assert "shared_with_lower_layers" not in config.driver_service["options"]
    assert config.shares_driver_service is True


# ------------------------------------------------- what a run says it will serve

def test_a_run_with_no_service_of_its_own_declares_nothing_about_what_is_served(tmp_path):
    assert RunConfig.load(_config(tmp_path / "bare")).served_models() == frozenset()


def test_what_a_run_serves_is_read_through_the_loader_that_expands_it(tmp_path):
    """Both sides of every comparison come out of one loader and one expansion.

    ``{self_base}`` and ``{self_adapter}`` are bound to the resolved generation
    while the configuration loads, so a self-iteration run's descriptor is the
    weights it will actually serve. Measuring this with two different bindings
    -- the template site on one side, a machine profile on the other -- is what
    produced a spurious "the paths differ" while I was writing this fix.
    """
    seed = _seed(tmp_path / "seed")
    lower = _self_iterating_service(tmp_path, seed, name="gen0", generations=1)
    config = RunConfig.load(lower)
    (descriptor,) = config.served_models()
    base = str(tmp_path / "gen0/base")
    # Generation 0 of an adapter chain is the bare base: the placeholder binds
    # to the empty string and the contract reads that as "no adapter".
    assert descriptor == (base, None, "native", "r1")


def test_a_weights_chain_serves_its_own_product_from_its_second_generation(tmp_path):
    """And that element equals nothing another run can declare, which is the point."""
    seed = _seed(tmp_path / "seed")
    chain = RunConfig.load(_self_iterating_service(tmp_path, seed, name="chain", generations=3))
    assert SERVES_OWN_PRODUCT in chain.served_models()
    assert len(chain.served_models()) == 2


def test_a_chain_that_promotes_its_harness_still_serves_one_model(tmp_path):
    """Promotion replaces one part, and ``self_iteration.SUBJECTS`` says which.

    A harness chain's served weights are the same in every generation, so it
    shares like any other run: the rule is "what this run promotes into what it
    serves", not "how many generations it runs".
    """
    seed = _seed(tmp_path / "seed")
    chain = RunConfig.load(_self_iterating_service(tmp_path, seed, name="hchain",
                                                   subject="harness", generations=3))
    assert SERVES_OWN_PRODUCT not in chain.served_models()
    assert len(chain.served_models()) == 1


def _self_iterating_service(tmp_path, seed: Path, *, name, subject="driver_weights",
                            generations=1, lower=None, options=None) -> Path:
    """A self-iteration run that also holds a driver service, written to disk.

    Built on the weights-chain fixture the layer tests use (its adapter form is
    the lightest real chain), plus the service block, because what this file is
    about is what such a run is *declared to serve*.
    """
    from test_layer_over_self_iteration import PROMOTES
    room = tmp_path / name
    room.mkdir()
    path, raw = setup_config(room)
    raw["agent"] = {**raw["agent"], "transport": "compute_worker", "worker": worker_settings()}
    raw["compute"] = {"backend": "rjob", "options": {"job_prefix": "x"}}
    section = {"subject": subject, "generations": generations}
    if subject == "driver_weights":
        base = room / "base"
        base.mkdir()
        (base / "config.json").write_text("{}", encoding="utf-8")
        section["weights"] = {"form": "adapter"}
        section["initial"] = {"harness": str(seed), "base": {"path": str(base), "revision": "r1"}}
        section["promotion"] = ({"mode": "never"} if generations == 1
                                else {**PROMOTES, "reference": "generation_weights"})
        served = {"model_source": "{self_base}", "adapter_source": "{self_adapter}",
                  "base_revision": "{self_base_revision}"}
    else:
        section["initial"] = {"harness": str(seed),
                              "driver": {"base_url": "http://localhost:8000/v1", "model": "controller"}}
        section["promotion"] = {"mode": "never"} if generations == 1 else PROMOTES
        served = {"model_source": "/models/base-27b"}
    raw["self_iteration"] = section
    raw["driver_service"] = {"plugin": "managed-vllm", "options": options or served}
    if lower is not None:
        raw["task_setup"] = {"plugin": "configured", "options": {
            "evaluation": {"plugin": "layer", "options": {
                "base_config": str(lower), "layers": [{}]}}}}
    path.write_text(json.dumps(raw), encoding="utf-8")
    return path


# ------------------------------------------------------------ the one-hop refusal

def test_a_lower_run_keeps_the_service_it_declares_for_its_own_launches(tmp_path):
    """Not refused: that block is what the lower run does when launched alone.

    ``self_osworld_weights_27b.json`` is both accept05's lower run and a
    standalone weights run. Refusing its ``driver_service`` would make a stack
    and a standalone launch need two copies of one configuration.
    """
    receipt = _checked(_stack(tmp_path, shared=True, lower_service=SERVICE))["driver_service"]
    assert receipt["own_service_plugin"] == "managed-vllm"
    assert receipt["shared_with_lower_layers"] is True and receipt["served_from_above"] is False
    assert receipt["lower_run"] == "served by the service held for this layer"


def test_any_run_may_declare_that_the_runs_below_it_use_its_service(tmp_path):
    """Holding a service is a fact about a run, not about its depth.

    The declaration lives inside a ``driver_service`` block, so only a run that
    has one can make it; whether that run is the top of a stack or the middle
    of it says nothing about whether the declaration is meaningful. Judging it
    by depth was the parent/child rule this fix removed.
    """
    receipt = _checked(_stack(tmp_path, shared=True,
                              lower_service={**SERVICE, "shared_with_lower_layers": True}))
    assert receipt["driver_service"]["lower_run"] == "served by the service held for this layer"


def test_the_accept05_shape_is_refused_and_the_refusal_names_the_option_only(tmp_path):
    """The two services answer to one model name and serve two different models."""
    config = _stack(tmp_path, shared=True, lower_service=CANDIDATE)
    with pytest.raises(ValueError) as refused:
        config._check_lower_run({})
    message = str(refused.value)
    assert "(L2)" in message and "adapter_source" in message
    assert "serve different models" in message
    # Keys, never values: this message reaches a launch summary and retained
    # evidence, and the values are the holder's absolute weight paths.
    assert "{self_adapter}" not in message and "/models/base-27b" not in message


@pytest.mark.parametrize("option", ["model_source", "adapter_source", "adapter_serving", "base_revision"])
def test_every_option_the_contract_serves_by_is_compared(tmp_path, option):
    """So a new serving option is added in one place, not found missing by a run."""
    import inspect
    from multivac_rsi.driver_services.contract import SERVED_MODEL_OPTIONS, ManagedModelService
    assert option in SERVED_MODEL_OPTIONS
    assert set(SERVED_MODEL_OPTIONS) <= set(inspect.signature(ManagedModelService.__init__).parameters)
    config = _stack(tmp_path / option, shared=True,
                    lower_service={**SERVICE, "options": {**SERVICE["options"], option: "other"}})
    with pytest.raises(ValueError, match=option):
        config._check_lower_run({})


@pytest.mark.parametrize("key,value", [("model", "another-model"), ("api_protocol", "messages")])
def test_a_run_asking_its_driver_for_something_else_is_not_served_by_the_shared_one(tmp_path, key, value):
    """The endpoint answers for one model name over one protocol."""
    config = _stack(tmp_path, shared=True, lower_driver={key: value})
    with pytest.raises(ValueError) as refused:
        config._check_lower_run({})
    message = str(refused.value)
    assert "(L2)" in message and key in message
    assert value not in message


def test_two_serving_libraries_over_the_same_weights_are_shared(tmp_path):
    """What is compared is what is served, not the library that would serve it.

    The lower run's own service is never started, so the library in its block
    is not what answers its Agent; what answers is the holder's endpoint, and
    the wire shape between them is ``agent.driver.api_protocol``, which is
    compared above. This is a deliberate narrowing: an earlier draft refused
    two plugins, which is a rule about how rather than about what.
    """
    receipt = _checked(_stack(tmp_path, shared=True,
                              lower_service={"plugin": "managed-sglang", "options": SERVICE["options"]}))
    assert receipt["driver_service"]["lower_run"] == "served by the service held for this layer"


def test_a_run_with_no_service_of_its_own_is_served_without_a_comparison(tmp_path):
    """It declares nothing about what is served to it, so there is nothing to compare."""
    receipt = _checked(_stack(tmp_path, shared=True, lower_service=None))
    assert receipt["driver_service"]["lower_run"] == "served by the service held for this layer"


def test_the_lower_run_is_checked_as_the_layer_will_start_it(tmp_path):
    """Two loads of one document through one loader: as written, and as started.

    A check that only loaded the author's block would count a deployment lease
    the run never takes; one that only loaded the stripped configuration could
    not ask what the run asks to be served. Neither reads the configuration
    through anything but ``RunConfig.load``.
    """
    config = _stack(tmp_path, shared=True, lower_service=SERVICE)
    assert _checked(config)["lower"]["checked"] == "check_plugins"
    off = _stack(tmp_path / "off", shared=False, lower_service=None)
    receipt = _checked(off)["driver_service"]
    assert receipt["lower_run"].startswith("its own service") and receipt["served_from_above"] is False


# ------------------------------------------------------------------- three layers

def test_three_layers_share_one_service_judged_by_one_function(tmp_path):
    """E-1: the union over the holder and both runs below it is one element."""
    config = _stack(tmp_path, shared=True, depth=3, lower_service=SERVICE, deepest_service=SERVICE)
    receipt = _checked(config)
    assert receipt["lower"]["checked"] == "check_plugins"
    assert receipt["driver_service"]["lower_run"] == "served by the service held for this layer"


def test_the_middle_layer_passes_on_the_service_it_was_handed(tmp_path):
    """E-2: the middle layer is both a served run and the one that serves below.

    The holder's declaration covers its whole subtree, and the platform takes
    the block out of each run's overlay one hop at a time, so the middle layer
    reaches the same judgement about the run below it that the top reached
    about it -- without repeating a declaration it never authored.
    """
    config = _stack(tmp_path, shared=True, depth=3, lower_service=SERVICE, deepest_service=SERVICE)
    lower = RunConfig.load(Path(config.task_setup_options["evaluation"]["options"]["base_config"]))
    middle = _checked_as_served(lower)
    assert middle["driver_service"]["served_from_above"] is True
    assert middle["driver_service"]["lower_run"] == "served by the service held for this layer"


def _checked_as_served(config: RunConfig) -> dict:
    """The receipt a run writes when a layer above it is holding its service."""
    findings: dict = {}
    config._check_lower_run(findings, served_from_above=config.served_models())
    return findings["layers"]


def test_the_refusal_names_the_layer_it_is_about_even_three_deep(tmp_path):
    """E-3: L3's service is judged against what is served to L3, and named L3."""
    config = _stack(tmp_path, shared=True, depth=3, lower_service=SERVICE, deepest_service=CANDIDATE)
    with pytest.raises(ValueError) as refused:
        config._check_lower_run({})
    message = str(refused.value)
    assert "(L3)" in message and "adapter_source" in message
    assert "(L2)" not in message
    assert "{self_adapter}" not in message


def test_a_middle_layer_that_promotes_its_own_model_cannot_be_served(tmp_path):
    """E-4: one function, so the middle layer is judged like any other run.

    This stack is refused three times over, and the order is the point. A
    layer already refuses a lower run of more than one generation (each
    generation re-seeds the Agent and drops the harness the layer installed),
    and ``check`` refuses a generation model served by a managed Driver
    service. The sharing reason is the one that comes out, because what a run
    serves is judged before its harness is read or its own check runs --
    measured by removing the marker, which leaves the second of those three.
    """
    seed = _seed(tmp_path / "seed")
    bottom = _config(tmp_path / "l3", service=SERVICE)
    middle = _self_iterating_service(tmp_path, seed, name="l2", generations=3, lower=bottom,
                                     options=SERVICE["options"])
    top = _config(tmp_path / "l1", service={**SERVICE, "shared_with_lower_layers": True}, lower=middle)
    with pytest.raises(ValueError) as refused:
        RunConfig.load(top)._check_lower_run({})
    message = str(refused.value)
    assert "(L2)" in message and "promotes its own driver_weights over 3 generations" in message


def test_the_same_configuration_serves_the_same_thing_launched_alone(tmp_path):
    """E-5: a run's own judgement does not change with who wrapped it."""
    seed = _seed(tmp_path / "seed")
    path = _self_iterating_service(tmp_path, seed, name="alone", generations=1)
    alone = RunConfig.load(path)
    wrapped = RunConfig.load(path, overlay=[])
    assert alone.served_models() == wrapped.served_models()
    # And the block is only taken out by the layer that holds a service for it:
    # loaded on its own, the run starts its own service.
    assert alone.driver_service["plugin"] == "managed-vllm"


# --------------------------------------------------------------- the receipt only

def test_the_receipt_says_what_this_run_does_and_leaves_the_layer_number_to_its_place(tmp_path):
    receipt = _checked(_stack(tmp_path, shared=True, depth=3))["driver_service"]
    assert set(receipt) == {"own_service_plugin", "served_from_above", "shared_with_lower_layers",
                            "lower_run"}
    assert not any("L1" in str(value) or "L2" in str(value) for value in receipt.values())


def test_the_receipt_never_prints_the_endpoint(tmp_path):
    """It is a loopback address on an ephemeral port, and this receipt is retained."""
    printed = json.dumps(_checked(_stack(tmp_path, shared=True, depth=3)))
    assert "base_url" not in printed and "127.0.0.1" not in printed


# ------------------------------------------------------ the comparison on its own

@pytest.mark.parametrize("mine,theirs,differs", [
    ({"model_source": "/w"}, {"model_source": "/w/"}, []),
    ({"model_source": "/w"}, {"model_source": "/w", "adapter_source": ""}, []),
    ({"model_source": "/w"}, {"model_source": "/w", "adapter_serving": "native"}, []),
    ({"model_source": "/w"}, {"model_source": "/w", "adapter_source": "/a"}, ["adapter_source"]),
    ({"model_source": "/w", "base_revision": "r1"}, {"model_source": "/w"}, ["base_revision"]),
    ({"model_source": "/a"}, {"model_source": "/b"}, ["model_source"]),
])
def test_the_comparison_reads_the_options_as_the_contract_does(mine, theirs, differs):
    """Free of any run: two declarations, one reading, two callers that cannot drift.

    The empty adapter is the contract's own reading -- "An empty adapter means
    the bare base: that is what generation 0 of an adapter chain serves" -- and
    a weights directory is a path, so a trailing slash is the same weights.
    """
    from multivac_rsi.driver_services.contract import compare_served_model
    assert compare_served_model(mine, theirs) == differs
    assert compare_served_model(theirs, mine) == differs
