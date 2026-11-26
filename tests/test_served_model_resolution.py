"""What a managed service is declared to serve must actually resolve.

``aisle_pka_estimation_self_weights.json`` declared
``driver_service.options.model_source: "{self_model}"`` while its own generation
chain is the ``adapter`` form, whose ``initial`` names a ``base`` and no
``model``. ``self_iteration.placeholders`` only offers ``{self_model}`` when the
generation record carries a ``model`` (``self_iteration.py``), so that chain
never supplied the name the service asked for -- and ``RunConfig``'s ``expand``
is a plain ``str.replace``, which leaves a name it cannot fill exactly as
written. The service was therefore told to serve a weights directory literally
called ``{self_model}``, and the only thing that would have noticed is
``ManagedModelService.__init__``'s ``model_source.is_dir()``, at run time, on a
card the layer above had already been holding for minutes.

Nothing in the check path looked at it: ``git grep model_source -- src scripts``
reaches only the base-model resolution in ``host.py`` / ``serve.py`` and two
post-training scripts. The launch pre-flight does not either -- it probes
``agent.driver`` endpoints, which ``scripts/launch_example.py`` says of itself,
and not the weights a service will read.

So this file checks the two halves of "serves what it says", over the whole
universe of configurations that have a chain to resolve against rather than over
the one configuration that was wrong:

* every ``{...}`` a service's path options name is supplied by that
  configuration's own chain, or is one of the names something else fills in;
* a chain in the ``adapter`` form declares an ``adapter_source``, because that
  block is what drives the run's **own Agent**, and a chain whose point is to
  improve an adapter would otherwise drive every generation from the bare base:
  the incumbent it promoted is never put in front of the model that produced
  the next one. Measured, so the claim stays the right size: with
  ``generations: 1`` ``{self_adapter}`` is the empty string throughout, so this
  declaration changes nothing a one-generation chain serves -- it is what the
  other four declare, what the receipt records, and what a second generation
  needs. It is **not** what decides the held-out comparison: the arms are
  served by the evaluation's own ``candidate_service`` against
  ``reference_id``, which this block never touches.
"""
import json
import re
from pathlib import Path

import pytest

from multivac_rsi import self_iteration
from multivac_rsi.driver_services.contract import SERVICE_PATH_OPTIONS
from multivac_rsi.run_config import RunConfig

from test_run_config import setup_config

ROOT = Path(__file__).resolve().parent.parent
CONFIGS = ROOT / 'examples' / 'run_configs'

#: The contract's own list of the options that are filesystem paths, so this
#: file and the refusal in ``RunConfig`` cannot drift apart and a fourth path
#: option is covered by both the moment it is added there.
PATH_OPTIONS = SERVICE_PATH_OPTIONS

#: Names filled in by something other than the generation chain:
#: ``{config_dir}`` and ``{run_dir}`` by ``RunConfig.load``, ``{site:NAME}`` by
#: the site profile, which binds them in the configuration's *text* before it is
#: parsed at all (``framework_images.config_text`` -> ``site_profile.bind_values``).
FILLED_ELSEWHERE = re.compile(r'\{config_dir\}|\{run_dir\}|\{site:[a-z][a-z0-9_]*\}')

TOKEN = re.compile(r'\{[^{}]*\}')

#: Every configuration here that declares a generation chain *and* holds a
#: managed service, so the universe is enumerated at the producer rather than
#: sampled: a new one joins this list or fails the count below.
WITH_CHAIN_AND_SERVICE = (
    'aisle_color_001_self_harness.json',
    'aisle_color_001_self_weights.json',
    'aisle_color_4targets_self_harness.json',
    'aisle_color_safety_self_harness.json',
    'aisle_pka_estimation_self_harness.json',
    'aisle_pka_estimation_self_weights.json',
    'rsibench_aime26_harness_27b_self.json',
    'rsibench_aime26_weights_27b_self.json',
    'self_adapter_gpqa_chain.json',
    'self_osworld_harness_27b.json',
    'self_osworld_weights_27b.json',
    'self_weights_gpqa.json',
    'self_weights_gpqa_chain.json',
)

#: The ones whose chain trains an adapter. Their services must serve it.
ADAPTER_FORM = (
    'aisle_color_001_self_weights.json',
    'aisle_pka_estimation_self_weights.json',
    'rsibench_aime26_weights_27b_self.json',
    'self_adapter_gpqa_chain.json',
    'self_osworld_weights_27b.json',
)


def _documents():
    for path in sorted(CONFIGS.glob('*.json')):
        yield path, json.loads(path.read_text(encoding='utf-8'))


def _chain_and_service():
    for path, document in _documents():
        if isinstance(document.get('self_iteration'), dict) and isinstance(
                document.get('driver_service'), dict):
            yield path, document


def test_the_configurations_with_a_chain_and_a_service_are_the_ones_named_here():
    """The universe, counted where it is produced.

    Without this a clause below can pass by iterating over nothing, and a new
    configuration can arrive with an unresolvable name and be checked by nobody.
    """
    found = sorted(path.name for path, _ in _chain_and_service())
    assert found == sorted(WITH_CHAIN_AND_SERVICE), (
        'the set of example configurations that have both a generation chain and a managed '
        'service changed. Add the new one to WITH_CHAIN_AND_SERVICE (and to ADAPTER_FORM if '
        'its chain trains an adapter) so the clauses below cover it: %r' % found)
    adapter = sorted(path.name for path, document in _chain_and_service()
                     if (document['self_iteration'].get('weights') or {}).get('form') == 'adapter')
    assert adapter == sorted(ADAPTER_FORM), (
        'the set of adapter-form chains changed: %r' % adapter)


@pytest.mark.parametrize('name', WITH_CHAIN_AND_SERVICE)
def test_every_name_a_service_path_asks_for_is_one_something_supplies(name):
    """Resolved against the configuration's *own* chain, the way a run does.

    ``RunConfig.load`` parses the chain, takes ``self_iteration.placeholders``
    and runs them over the whole document, so a name that map does not hold is
    not substituted and is not reported either.
    """
    path = CONFIGS / name
    document = json.loads(path.read_text(encoding='utf-8'))
    section = self_iteration.parse_section(document['self_iteration'], path.parent)
    supplied = set(self_iteration.placeholders(self_iteration.resolve_generation(section)))
    options = document['driver_service'].get('options') or {}
    for option in PATH_OPTIONS:
        value = options.get(option)
        if not isinstance(value, str):
            continue
        for token in TOKEN.findall(value):
            assert token in supplied or FILLED_ELSEWHERE.fullmatch(token), (
                '%s: driver_service.options.%s asks for %s, which this run\'s own chain does not '
                'supply (it offers %s) and nothing else fills in. The service would be given the '
                'name itself as a path. An adapter-form chain serves {self_base} plus '
                '{self_adapter}; {self_model} exists only where the chain carries a model.'
                % (name, option, token, ', '.join(sorted(supplied)) or 'nothing'))


@pytest.mark.parametrize('name', ADAPTER_FORM)
def test_a_chain_that_trains_an_adapter_declares_a_service_that_serves_it(name):
    """The second half: resolving is not the same as serving.

    ``{self_base}`` alone resolves perfectly well and serves the bare base, so a
    configuration can pass the clause above and still never put the adapter it
    trains in front of the Agent it drives. What this does *not* reach is the
    held-out comparison: the candidate arm is served by the evaluation's
    ``candidate_service`` with its own ``adapter_base``, against
    ``reference_id``, and none of that is this block.

    The three names are what the other adapter-form
    configurations declare, and ``base_revision`` is one of them because it is
    what the receipt records, and what the shared-service comparison the OSWorld
    lane is building will read (``SERVED_MODEL_OPTIONS``, not on this branch).
    """
    document = json.loads((CONFIGS / name).read_text(encoding='utf-8'))
    options = document['driver_service'].get('options') or {}
    assert options.get('adapter_source') == '{self_adapter}', (
        '%s trains an adapter and the service that drives its own Agent does not serve one: '
        'declare "adapter_source": "{self_adapter}". Without it every generation is driven '
        'by the bare base, so the chain never puts its own incumbent in front of the model '
        'that produces the next one.' % name)
    assert options.get('model_source') == '{self_base}', (
        '%s should serve the chain\'s base, not %r' % (name, options.get('model_source')))
    assert options.get('base_revision') == '{self_base_revision}', (
        '%s does not record which base revision it serves; the receipt and the shared-service '
        'comparison both read it' % name)


def _loaded_with_service(tmp_path, options):
    """The minimal configuration of ``test_run_config``, plus a managed service.

    It declares no generation chain, which is the point: the names a chain would
    supply are exactly the ones nothing fills in here.
    """
    import json
    path, raw = setup_config(tmp_path)
    raw['driver_service'] = {'plugin': 'managed-vllm', 'options': options}
    path.write_text(json.dumps(raw), encoding='utf-8')
    return RunConfig.load(path)


def _loaded_without_service(tmp_path):
    """The same minimal configuration, left as it is: no managed service.

    ``_loaded_with_service`` adds one to this; a run that configures none is
    this configuration unmodified. RunConfig is a frozen dataclass, so a
    clause cannot take the field off a loaded one -- and it should not want
    to: the shape under test is a configuration that never declared a service,
    not a loaded one with a field knocked out.
    """
    path, _raw = setup_config(tmp_path)
    return RunConfig.load(path)


def _refusal(options):
    """Put the rule the question it is asked at launch, and return what it said.

    The rule moved out of ``RunConfig.load`` and into ``launch_readiness``: the
    reason to refuse is that the service dies as it starts while holding a card,
    and whether this run starts one at all is known only once the task setup's
    plugin is in hand. So these clauses ask the rule, and the clause below pins
    that the stage which knows still asks it.
    """
    from multivac_rsi.run_config import _check_service_paths_resolved
    return _check_service_paths_resolved(options)


def test_a_run_that_does_start_a_managed_driver_reaches_the_refusal(tmp_path):
    """The wiring rather than the rule: the stage that knows still asks.

    This is the stage the defect walked straight through -- all four layer
    configurations above the pKa run checked green, because no check path read
    ``model_source``. The agentless half is pinned end to end by
    ``test_launch_worst_case.py::test_a_score_only_run_counts_no_managed_driver_against_its_gpus``,
    which grafts a managed service onto a score-only run and expects it to pass:
    nothing starts it, so nothing can die holding a card.
    """
    from multivac_rsi.launch_readiness import LaunchRefusal
    from multivac_rsi.task_package import load_task_package
    config = _loaded_with_service(tmp_path, {'model_source': '{self_model}'})
    package = load_task_package(config.package)
    # setup=None is the no-plugin path the report describes in its own words,
    # and with no plugin there is no `agentless`, so this counts as a run that
    # starts a Driver. Other items may refuse as well -- every refusal is
    # collected and joined -- so this asks whether mine is among them.
    with pytest.raises(LaunchRefusal) as refused:
        config.launch_readiness(package, {}, setup=None, environ={})
    assert 'driver_service.options.model_source' in refused.value.public_message, (
        refused.value.public_message)


def test_a_service_path_naming_something_nobody_fills_in_is_refused(tmp_path):
    """Red on 186f2eda: the check passed and the run died hours later.

    The message has to name the option and the name, because the refusal that
    used to catch this was ``invalid managed service assets or port`` from
    ``ManagedModelService.__init__`` -- one sentence for three different causes,
    raised at run time inside a lease.
    """
    with pytest.raises(ValueError) as refused:
        _refusal({'model_source': '{self_model}'})
    said = str(refused.value)
    assert 'driver_service.options.model_source' in said, said
    assert '{self_model}' in said, said
    assert '{self_base}' in said and '{self_adapter}' in said, (
        'the refusal should say what an adapter-form chain does offer: ' + said)


def test_the_refusal_reads_every_path_option_the_contract_names(tmp_path):
    """Not just ``model_source``: the adapter and the staged runtime too.

    An adapter named but not filled in would be transferred to
    ``/job/adapter`` as a directory called ``{self_adapter}``, and a run that
    serves no adapter compares the reference against the reference.
    """
    for option in PATH_OPTIONS:
        with pytest.raises(ValueError) as refused:
            _refusal({option: '{nobody_fills_this_in}'})
        assert 'driver_service.options.' + option in str(refused.value)


def test_an_unbound_site_value_is_left_to_the_profile(tmp_path):
    """Not a red-first clause: a guard on the refusal's own blast radius.

    ``{site:NAME}`` is bound in the configuration's text before it is parsed, so
    a run loaded without a profile -- which is how the layer configurations are
    read in tests -- still carries it here. Refusing it would refuse the eight
    values under ``examples/`` that name the base model this way, and it has a
    refusal of its own further on.
    """
    # The rule is asked first, because it is the rule that could refuse it;
    # that the value also survives a load is the second half.
    left = _refusal({'model_source': '{site:base_model_qwen3_8_27b}'})
    assert left['site_values_left_to_the_profile'] == [
        'model_source={site:base_model_qwen3_8_27b}'], left
    config = _loaded_with_service(
        tmp_path, {'model_source': '{site:base_model_qwen3_8_27b}'})
    assert config.driver_service['options']['model_source'] == '{site:base_model_qwen3_8_27b}'


def test_an_option_that_is_not_a_path_is_not_refused_for_a_name(tmp_path):
    """Why the refusal reads three options and not the whole block.

    A path has to be readable, and a name left in one is a directory that does
    not exist. The rest of the block is not like that:

    * ``base_revision`` is a label. A wrong one is wrong in the receipt and in
      the shared-service comparison, which is a different failure with a
      different owner, and refusing it here would refuse a configuration that
      is merely loaded without the chain that fills it in.
    * ``server_args`` carries literal braces on purpose: 24 values under
      ``examples/`` do, all of them JSON the serving library parses itself
      (``{"enable_thinking": true}``, ``{"repetition_penalty": 1.05}``).

    What pins the scope is the ``base_revision`` assertion: widening the refusal
    from ``SERVICE_PATH_OPTIONS`` to every option turns it red (measured). The
    ``server_args`` assertion pins nothing by itself -- the refusal reads string
    values and ``server_args`` is a list, so reaching it would take widening the
    option set *and* the value handling, and a mutation that did only the second
    left this file green. It is here as the measured example of why literal
    braces in this block are ordinary.
    """
    block = {'model_source': '/somewhere/real',
             'base_revision': '{self_base_revision}',
             'server_args': ['--default-chat-template-kwargs', '{"enable_thinking": true}']}
    found = _refusal(block)
    assert found['path_options_read'] == ['model_source'], found
    assert found['site_values_left_to_the_profile'] == [], found
    config = _loaded_with_service(tmp_path, dict(block))
    options = config.driver_service['options']
    assert options['base_revision'] == '{self_base_revision}'
    assert options['server_args'][1] == '{"enable_thinking": true}'


def test_a_pass_leaves_a_finding_the_report_can_tell_from_silence():
    """What the first real launch of this item got wrong.

    ``item_status`` reads a ``None`` finding as **absent** -- "a key that is
    not in the report at all" -- and the rule returned nothing on success, so
    ``pkasmoke07-20261126zb`` checked green and its launch summary said
    ``driver_service_paths: absent``. A check that passes and records nothing
    reads exactly like one that never ran, which is the confusion
    ``item_statuses`` exists to end.
    """
    from multivac_rsi.launch_readiness import item_status
    found = _refusal({'model_source': '/somewhere/real', 'adapter_source': '/also/real'})
    assert item_status(found) == 'checked', found
    assert found['path_options_read'] == ['model_source', 'adapter_source']
    # And a service with no string path option says so rather than claiming a
    # pass over an empty set -- `not-checked`, with its reason.
    none_read = _refusal({'server_args': ['--whatever']})
    assert item_status(none_read) == 'not-checked', none_read
    assert 'no path option' in none_read['reason']


def test_the_item_is_one_the_report_expects():
    """Not an extra key: an item nobody lists is one nobody notices is missing."""
    from multivac_rsi.launch_readiness import ITEMS, item_statuses
    assert 'driver_service_paths' in ITEMS
    # With the key absent from a report, the status says so by name.
    assert item_statuses({}).get('driver_service_paths') == 'absent'


def test_a_run_with_no_managed_driver_records_why_rather_than_nothing(tmp_path):
    """The branch that skips still leaves a finding, and the report has a word.

    ``item_status`` draws on a fixed vocabulary -- absent / not-checked /
    unchecked / empty / checked -- and only the last means the check ran and
    passed. A skip that recorded nothing would read as "absent", the same word
    as a key that was never in the report. The two checking branches are
    covered above through ``_refusal``; this one drives the wiring, because
    "every branch leaves content" is a claim about the wiring, not the rule.
    """
    from multivac_rsi.launch_readiness import LaunchRefusal, item_status
    from multivac_rsi.task_package import load_task_package
    config = _loaded_without_service(tmp_path)
    assert not config.driver_service, 'this configuration must declare no managed Driver'
    package = load_task_package(config.package)
    try:
        report = config.launch_readiness(package, {}, setup=None, environ={})
    except LaunchRefusal as refused:
        raise AssertionError('a run with no managed Driver was refused at launch: %s'
                             % refused.public_message)
    finding = report['driver_service_paths']
    assert finding == {'checked': False,
                       'reason': 'this run configures no managed Driver'}, finding
    assert item_status(finding) == 'not-checked'

def test_an_agentless_run_records_why_rather_than_nothing(tmp_path):
    """The third branch: no Agent, so no managed Driver, so nothing to check.

    The path option here is ``{self_model}`` -- the very shape that is refused
    for a run which does start a Driver. So this clause pins both halves at
    once: the skip leaves a reason the report can name, and an agentless run
    is not refused over a service it never starts. Refusing it was the defect
    in ``966c1e9c``.
    """
    from types import SimpleNamespace

    from multivac_rsi.launch_readiness import LaunchRefusal, item_status
    from multivac_rsi.task_package import load_task_package
    config = _loaded_with_service(tmp_path, {'model_source': '{self_model}'})
    package = load_task_package(config.package)
    setup = SimpleNamespace(_plugin=SimpleNamespace(agentless=True))
    try:
        report = config.launch_readiness(package, {}, setup=setup, environ={})
    except LaunchRefusal as refused:
        raise AssertionError('an agentless run was refused at launch: %s'
                             % refused.public_message)
    finding = report['driver_service_paths']
    assert finding == {'checked': False,
                       'reason': 'an agentless run starts no managed Driver'}, finding
    assert item_status(finding) == 'not-checked'
