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
* a chain in the ``adapter`` form declares an ``adapter_source``, because a run
  whose purpose is to improve an adapter and whose service is declared without
  one serves the bare base -- and then its held-out comparison is the reference
  against the reference, which reads like a result and is not one.
"""
import json
import re
from pathlib import Path

import pytest

from multivac_rsi import self_iteration

ROOT = Path(__file__).resolve().parent.parent
CONFIGS = ROOT / 'examples' / 'run_configs'

#: The options the contract turns into filesystem paths
#: (``ManagedModelService.__init__``). They are the ones a left-over
#: placeholder makes unreadable; ``server_args`` deliberately carries literal
#: braces (``{"enable_thinking": true}``), so it is not one of them.
PATH_OPTIONS = ('model_source', 'adapter_source', 'runtime_source_root')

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
    trains in front of the model. The three names are what the other adapter-form
    configurations declare, and ``base_revision`` is one of them because it is
    what the receipt records and what the shared-service comparison reads
    (``driver_services.contract.SERVED_MODEL_OPTIONS``).
    """
    document = json.loads((CONFIGS / name).read_text(encoding='utf-8'))
    options = document['driver_service'].get('options') or {}
    assert options.get('adapter_source') == '{self_adapter}', (
        '%s trains an adapter and its managed service does not serve one: '
        'declare "adapter_source": "{self_adapter}". Without it the run serves the bare base, '
        'and its held-out comparison is the reference against the reference.' % name)
    assert options.get('model_source') == '{self_base}', (
        '%s should serve the chain\'s base, not %r' % (name, options.get('model_source')))
    assert options.get('base_revision') == '{self_base_revision}', (
        '%s does not record which base revision it serves; the receipt and the shared-service '
        'comparison both read it' % name)
