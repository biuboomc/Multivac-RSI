"""Self-iteration over a fixed base model and a LoRA adapter.

A ``driver_weights`` run with ``weights.form: adapter`` iterates an adapter
over a base model it never copies, never hashes and never promotes: the
generation artifact is ``adapter_config.json`` plus ``adapter_model.safetensors``
and whatever the training library saved beside them. These tests hold three
things that the earlier full-weights chain had no way to state.

* An artifact that carries full or merged weights is not an adapter generation,
  and promoting it is refused rather than stored.
* The managed Driver serves the base *with* the adapter, under the name the
  Agent's own Driver requests, so generation k+1's requests reach generation
  k's adapter without the Agent being reconfigured.
* One run configuration serves every generation of the chain: generation 0 has
  no parent adapter, and the absence is expressible -- an empty training asset
  is absent and an empty "continue from this adapter" trains from the base.
"""
import json
from types import SimpleNamespace

import pytest

from multivac_rsi import self_iteration
from multivac_rsi.agent_driver import AgentDriverSpec
from multivac_rsi.artifacts import path_identity
from multivac_rsi_serving_builtin.vllm import ManagedVllmService, lora_rank
from multivac_rsi.generation import GenerationRegistry

IMAGE = 'registry.example/project@sha256:' + '1' * 64


def adapter_dir(root, *, rank=16, extra=None):
    """A PEFT LoRA adapter as a training library really saves one."""
    root.mkdir(parents=True, exist_ok=True)
    (root / 'adapter_config.json').write_text(json.dumps({
        'peft_type': 'LORA', 'r': rank, 'lora_alpha': 2 * rank,
        'target_modules': ['q_proj', 'v_proj'],
        'base_model_name_or_path': '/job/training/inputs/model'}), encoding='utf-8')
    (root / 'adapter_model.safetensors').write_bytes(b'\0' * 2048)
    (root / 'README.md').write_text('trained by a test\n', encoding='utf-8')
    for name, payload in (extra or {}).items():
        (root / name).write_bytes(payload)
    return root


def base_dir(root):
    """A base model directory: only its config.json is ever read."""
    root.mkdir(parents=True, exist_ok=True)
    (root / 'config.json').write_text(json.dumps({
        'architectures': ['Qwen3_5ForConditionalGeneration'], 'model_type': 'qwen3_5'}), encoding='utf-8')
    (root / 'model-00001-of-00002.safetensors').write_bytes(b'\0' * 64)
    return root


class Journal:
    def __init__(self):
        self.events = []

    def append(self, event, **fields):
        self.events.append((event, fields))


def host_for(run_dir, *, training=None):
    journal = Journal()
    host = SimpleNamespace(run_dir=run_dir, generations=GenerationRegistry(), journal=journal,
                           trajectory_journal=lambda: journal, training_action=lambda: training)
    host.set_rsi_id = host.generations.set_rsi_id
    run_dir.mkdir(parents=True, exist_ok=True)
    return host


def section_for(tmp_path, *, parent=None, lineage='continue', adapter=None, mode='always'):
    base = base_dir(tmp_path / 'base/snapshots/1d4bf0f2')
    initial = {'base': {'path': str(base), 'revision': '1d4bf0f2'}}
    if adapter is not None:
        initial['adapter'] = {'path': str(adapter), 'sha256': path_identity(adapter)['sha256']}
    return self_iteration.parse_section(
        {'subject': 'driver_weights', 'weights': {'form': 'adapter', 'lineage': lineage},
         'initial': initial, 'parent': parent, 'promotion': {'mode': mode}}, tmp_path)


# -- what an adapter artifact is ----------------------------------------


def test_an_adapter_artifact_is_a_lora_and_nothing_more(tmp_path):
    root = adapter_dir(tmp_path / 'a')
    details = self_iteration.validate_adapter(root)
    assert details['rank'] == 16 and details['target_modules'] == ['q_proj', 'v_proj']
    assert sorted(details['files']) == ['README.md', 'adapter_config.json', 'adapter_model.safetensors']


@pytest.mark.parametrize('change, message', [
    (lambda root: (root / 'model-00001-of-00002.safetensors').write_bytes(b'0' * 8), 'full or merged weights'),
    (lambda root: (root / 'pytorch_model.bin').write_bytes(b'0' * 8), 'full or merged weights'),
    (lambda root: (root / 'model.safetensors.index.json').write_text('{}'), 'full or merged weights'),
    (lambda root: (root / 'adapter_config.json').unlink(), 'requires adapter_config.json'),
    (lambda root: (root / 'adapter_model.safetensors').unlink(), 'adapter_model.safetensors'),
    (lambda root: (root / 'link.bin').symlink_to(root / 'adapter_model.safetensors'), 'links'),
    (lambda root: (root / 'adapter_config.json').write_text('{"peft_type": "LORA"}'), 'positive LoRA rank'),
    (lambda root: (root / 'adapter_config.json').write_text('{"peft_type": "IA3", "r": 8}'), 'LoRA adapter'),
])
def test_an_artifact_that_is_not_an_adapter_is_refused(tmp_path, change, message):
    root = adapter_dir(tmp_path / 'a')
    change(root)
    with pytest.raises(ValueError, match=message):
        self_iteration.validate_adapter(root)


def test_an_adapter_over_its_size_limit_is_refused(tmp_path):
    root = adapter_dir(tmp_path / 'a')
    with pytest.raises(ValueError, match='size limit'):
        self_iteration.validate_adapter(root, max_bytes=16)


# -- the section and its placeholders -----------------------------------


@pytest.mark.parametrize('raw, message', [
    ({'subject': 'driver_weights', 'weights': {'form': 'adapter'}, 'initial': {}}, 'requires self_iteration.initial.base'),
    ({'subject': 'driver_weights', 'weights': {'form': 'adapter'},
      'initial': {'base': {'path': 'b', 'revision': 'r'}, 'model': {'path': 'm', 'sha256': '0' * 64}}},
     'names a base, not a model'),
    ({'subject': 'harness', 'weights': {'form': 'adapter'}, 'initial': {'harness': 'h'}},
     'belongs to driver_weights'),
    ({'subject': 'driver_weights', 'weights': {'form': 'adapter'}, 'initial': {'base': {'path': 'b'}}},
     'base model revision'),
    ({'subject': 'driver_weights', 'weights': {'form': 'merged'}, 'initial': {'base': {'path': 'b', 'revision': 'r'}}},
     'form must be full or adapter'),
    ({'subject': 'driver_weights', 'weights': {'form': 'adapter', 'lineage': 'branch'},
      'initial': {'base': {'path': 'b', 'revision': 'r'}}}, 'continue or restart'),
    ({'subject': 'driver_weights', 'initial': {'model': {'path': 'm', 'sha256': '0' * 64},
                                               'base': {'path': 'b', 'revision': 'r'}}},
     'belong to the adapter weights form'),
])
def test_invalid_adapter_sections_are_refused(tmp_path, raw, message):
    with pytest.raises(ValueError, match=message):
        self_iteration.parse_section(raw, tmp_path)


def test_generation_zero_serves_the_bare_base(tmp_path):
    section = section_for(tmp_path)
    state = self_iteration.resolve_generation(section)
    values = self_iteration.placeholders(state)
    assert values['{self_base}'] == str(tmp_path / 'base/snapshots/1d4bf0f2')
    assert values['{self_base_revision}'] == '1d4bf0f2'
    # The absence is the point: one configuration serves every generation.
    assert values['{self_adapter}'] == '' and values['{self_adapter_sha256}'] == ''
    assert values['{self_training_adapter}'] == '' and values['{self_adapter_input}'] == ''
    assert '{self_model}' not in values


def test_an_initial_adapter_is_served_and_continued(tmp_path):
    adapter = adapter_dir(tmp_path / 'given')
    section = section_for(tmp_path, adapter=adapter)
    values = self_iteration.placeholders(self_iteration.resolve_generation(section))
    assert values['{self_adapter}'] == str(adapter)
    assert values['{self_training_adapter}'] == str(adapter)
    assert values['{self_adapter_input}'] == '{input:self_adapter}'


def test_restart_lineage_serves_an_adapter_it_does_not_train_from(tmp_path):
    adapter = adapter_dir(tmp_path / 'given')
    section = section_for(tmp_path, adapter=adapter, lineage='restart')
    values = self_iteration.placeholders(self_iteration.resolve_generation(section))
    assert values['{self_adapter}'] == str(adapter), 'the generation still serves it'
    assert values['{self_training_adapter}'] == '' and values['{self_adapter_input}'] == ''


def test_the_base_is_verified_but_never_hashed(tmp_path):
    section = section_for(tmp_path)
    state = self_iteration.resolve_generation(section)
    host = host_for(tmp_path / 'runs/r0')
    lineage = self_iteration.begin(host, section, state)
    weights = lineage['generation']['weights']
    assert weights['form'] == 'adapter' and weights['adapter'] is None
    assert weights['base'] == {'path': str(tmp_path / 'base/snapshots/1d4bf0f2'), 'revision': '1d4bf0f2'}
    assert 'sha256' not in weights['base'], 'a base model is identified by its revision'
    assert weights['revision_source'] == 'path'
    assert host.generations.get('gen0').weight_dir == str(tmp_path / 'base/snapshots/1d4bf0f2')
    event, fields = host.journal.events[0]
    assert event == 'self_iteration_generation'
    assert (fields['weights_form'], fields['base_revision']) == ('adapter', '1d4bf0f2')


def test_a_base_that_is_not_a_model_is_refused(tmp_path):
    section = section_for(tmp_path)
    (tmp_path / 'base/snapshots/1d4bf0f2/config.json').unlink()
    with pytest.raises((ValueError, OSError)):
        self_iteration.begin(host_for(tmp_path / 'runs/r0'), section, self_iteration.resolve_generation(section))


# -- promotion ----------------------------------------------------------


def finished(tmp_path, candidate, *, training=None):
    section = section_for(tmp_path)
    state = self_iteration.resolve_generation(section)
    host = host_for(tmp_path / 'runs/parent', training=training)
    self_iteration.begin(host, section, state)
    record = self_iteration.promote(host, section, state, {'ok': True, 'selected_attempt_id': 'a1'},
                                    candidate, provenance={'job_id': 'train-1'})
    return host, section, record


def test_only_the_adapter_is_stored_and_its_provenance_recorded(tmp_path):
    candidate = adapter_dir(tmp_path / 'candidate', rank=8)
    training = SimpleNamespace(recipe_provenance=lambda job_id: {
        'training_job_id': job_id, 'training_plan_sha256': 'p' * 64, 'training_library': 'llamafactory',
        'training_recipe_sha256': 'r' * 64, 'recipe_policy_sha256': 'y' * 64,
        'adapter_input': None, 'base_job_id': None} if job_id == 'train-1' else None)
    host, _, record = finished(tmp_path, candidate, training=training)
    promoted = host.run_dir / 'self_iteration/generation/adapter'
    assert record['promoted'] is True and record['artifact']['path'] == str(promoted)
    assert sorted(path.name for path in promoted.iterdir()) == \
        ['README.md', 'adapter_config.json', 'adapter_model.safetensors']
    assert record['adapter']['rank'] == 8
    assert record['provenance']['base_revision'] == '1d4bf0f2'
    assert record['provenance']['parent_adapter_sha256'] is None, 'generation 0 trained from the base'
    assert record['provenance']['training_recipe_sha256'] == 'r' * 64
    assert record['provenance']['training_library'] == 'llamafactory'
    event, fields = host.journal.events[-1]
    assert event == 'self_iteration_promotion' and fields['adapter_rank'] == 8
    assert fields['training_recipe_sha256'] == 'r' * 64


@pytest.mark.parametrize('name', ['model-00001-of-00002.safetensors', 'pytorch_model.bin'])
def test_promoting_full_weights_is_refused(tmp_path, name):
    """The refusal that keeps a chain's artifacts the size of an adapter."""
    candidate = adapter_dir(tmp_path / 'candidate', extra={name: b'\0' * 4096})
    with pytest.raises(ValueError, match='full or merged weights'):
        finished(tmp_path, candidate)
    assert not (tmp_path / 'runs/parent/self_iteration').exists(), 'nothing was stored'


def test_a_merged_checkpoint_is_refused_even_without_an_adapter_config(tmp_path):
    candidate = tmp_path / 'merged'
    base_dir(candidate)
    with pytest.raises(ValueError, match='full or merged weights'):
        finished(tmp_path, candidate)


def test_the_next_generation_continues_from_the_promoted_adapter(tmp_path):
    candidate = adapter_dir(tmp_path / 'candidate', rank=8)
    host, _, record = finished(tmp_path, candidate)
    child = self_iteration.resolve_generation(section_for(tmp_path, parent=str(host.run_dir)))
    generation = child['generation']
    assert generation['index'] == 1 and generation['origin'] == 'promoted'
    weights = generation['weights']
    assert weights['adapter']['path'] == record['artifact']['path']
    assert weights['adapter']['sha256'] == record['artifact']['sha256']
    assert weights['parent_adapter_sha256'] is None, 'generation 0 served no adapter'
    assert weights['base']['revision'] == '1d4bf0f2', 'the base does not move'
    values = self_iteration.placeholders(child)
    assert values['{self_adapter}'] == record['artifact']['path']
    assert values['{self_adapter_input}'] == '{input:self_adapter}'


def test_a_tampered_promoted_adapter_cannot_drive_the_next_generation(tmp_path):
    host, _, record = finished(tmp_path, adapter_dir(tmp_path / 'candidate'))
    promoted = host.run_dir / 'self_iteration/generation/adapter'
    (promoted / 'adapter_model.safetensors').write_bytes(b'\1' * 2048)
    with pytest.raises(ValueError, match='recorded identity'):
        self_iteration.resolve_generation(section_for(tmp_path, parent=str(host.run_dir)))


def test_a_parent_that_served_another_base_cannot_be_continued(tmp_path):
    host, _, _ = finished(tmp_path, adapter_dir(tmp_path / 'candidate'))
    other = base_dir(tmp_path / 'other/snapshots/ffff')
    section = self_iteration.parse_section(
        {'subject': 'driver_weights', 'weights': {'form': 'adapter'},
         'initial': {'base': {'path': str(other), 'revision': 'ffff'}},
         'parent': str(host.run_dir), 'promotion': {'mode': 'always'}}, tmp_path)
    with pytest.raises(ValueError, match='different base model or revision'):
        self_iteration.resolve_generation(section)


def test_a_full_weights_parent_cannot_become_an_adapter_chain(tmp_path):
    """The two forms are not interchangeable mid-chain."""
    lineage = tmp_path / 'runs/old/control/self_iteration'
    lineage.mkdir(parents=True)
    (lineage / 'lineage.json').write_text(json.dumps({
        'schema_version': self_iteration.LINEAGE_SCHEMA, 'run_id': 'old', 'subject': 'driver_weights',
        'generation': {'index': 0, 'origin': 'initial',
                       'model': {'path': str(tmp_path / 'ckpt'), 'sha256': '0' * 64},
                       'driver': None, 'harness': None},
        'parent': None, 'depth': 0, 'promotion': {'mode': 'always'}}), encoding='utf-8')
    (lineage / 'promotion.json').write_text(json.dumps({
        'schema_version': self_iteration.PROMOTION_SCHEMA, 'subject': 'driver_weights',
        'generation_id': 'gen0', 'mode': 'always', 'promoted': False, 'reason': 'none'}), encoding='utf-8')
    with pytest.raises(ValueError, match='weights form differs'):
        self_iteration.resolve_generation(section_for(tmp_path, parent=str(tmp_path / 'runs/old')))


# -- the managed Driver -------------------------------------------------


def service_for(tmp_path, **options):
    return ManagedVllmService(image=IMAGE, model_source=base_dir(tmp_path / 'base'),
                              runtime_source_root=tmp_path, context=4096, output_allowance=64,
                              ttl_s=600, **options)


def test_the_served_name_does_not_change_when_an_adapter_is_added(tmp_path):
    adapter = adapter_dir(tmp_path / 'a', rank=16)
    driver = AgentDriverSpec(kind='local_serve', base_url='http://pending/v1', model='rsi-driver')
    bare = service_for(tmp_path).server_argv(driver=driver, weights='/job/model', adapter=None,
                                             environment={'PYTHONPATH': '/job/runtime'},
                                             runtime={'PYTHONPATH': '/job/runtime'})
    assert '--enable-lora' not in bare
    assert bare[bare.index('--served-model-name') + 1] == 'rsi-driver'

    service = service_for(tmp_path, adapter_source=adapter)
    argv = service.server_argv(driver=driver, weights='/job/model', adapter='/job/adapter',
                               environment={'PYTHONPATH': '/job/runtime'},
                               runtime={'PYTHONPATH': '/job/runtime'})
    # The Agent keeps requesting 'rsi-driver'; what answers it is base+adapter.
    assert argv[argv.index('--lora-modules') + 1] == 'rsi-driver=/job/adapter'
    assert argv[argv.index('--served-model-name') + 1] == 'rsi-driver-base'
    assert argv[argv.index('--max-lora-rank') + 1] == '16'
    assert argv[argv.index('--model') + 1] == '/job/model'


def test_the_lora_rank_comes_from_the_adapter(tmp_path):
    service = service_for(tmp_path, adapter_source=adapter_dir(tmp_path / 'a', rank=24))
    assert service.adapter['rank'] == 24 and service.max_lora_rank == 32
    assert lora_rank(8) == 8 and lora_rank(9) == 16
    with pytest.raises(ValueError, match='exceeds the ranks'):
        lora_rank(1024)
    with pytest.raises(ValueError, match='serves nothing'):
        service_for(tmp_path, max_lora_rank=16)


@pytest.mark.parametrize('flag', ['--enable-lora', '--lora-modules', '--max-lora-rank'])
def test_server_args_cannot_move_the_adapter_that_answers(tmp_path, flag):
    with pytest.raises(ValueError, match='cannot override'):
        service_for(tmp_path, adapter_source=adapter_dir(tmp_path / 'a'), server_args=[flag, 'other'])


def test_the_model_listing_must_show_the_adapter_under_the_served_name(tmp_path):
    driver = AgentDriverSpec(kind='local_serve', base_url='http://pending/v1', model='rsi-driver')
    service = service_for(tmp_path, adapter_source=adapter_dir(tmp_path / 'a'))
    service.server_argv(driver=driver, weights='/job/model', adapter='/job/adapter',
                        environment={}, runtime={'PYTHONPATH': '/job/runtime'})
    listing = {'data': [{'id': 'rsi-driver-base', 'max_model_len': 4096}, {'id': 'rsi-driver'}]}
    assert service.endpoint_serves(listing, driver)
    assert service.endpoint_serves({'data': [{'id': 'rsi-driver-base', 'max_model_len': 4096},
                                             {'id': 'rsi-driver', 'max_model_len': 4096}]}, driver)
    assert not service.endpoint_serves({'data': [{'id': 'rsi-driver-base', 'max_model_len': 4096}]}, driver)
    assert not service.endpoint_serves({'data': [{'id': 'rsi-driver', 'max_model_len': 4096}]}, driver)
    assert not service.endpoint_serves({'data': [{'id': 'rsi-driver-base', 'max_model_len': 4096},
                                                 {'id': 'rsi-driver', 'max_model_len': 1024}]}, driver)


def test_a_lora_card_whose_bound_is_null_states_no_bound_of_its_own(tmp_path):
    """The listing a real vLLM produced, which this service used to refuse.

    In run v02lora-chain-20261117a gen1's server was up, had logged ``Loaded
    new LoRA adapter: name 'minicpm-driver', path '/job/adapter'``, and
    answered ``/v1/models`` 200 with exactly these two cards -- and the managed
    service polled it for 50 minutes until the run was stopped by hand, because
    a LoRA card carrying ``max_model_len: null`` was read as a card stating a
    *different* bound. A null bound is no bound: the base card is where the
    context is read.
    """
    driver = AgentDriverSpec(kind='local_serve', base_url='http://pending/v1', model='rsi-driver')
    service = service_for(tmp_path, adapter_source=adapter_dir(tmp_path / 'a'))
    service.server_argv(driver=driver, weights='/job/model', adapter='/job/adapter',
                        environment={}, runtime={'PYTHONPATH': '/job/runtime'})
    served = {'data': [
        {'id': 'rsi-driver-base', 'max_model_len': 4096, 'root': '/job/model', 'parent': None},
        {'id': 'rsi-driver', 'max_model_len': None, 'root': '/job/adapter',
         'parent': 'rsi-driver-base'}]}
    assert service.endpoint_serves(served, driver)
    # A card that really states another bound is still refused, and so is a
    # listing whose base card states one.
    assert not service.endpoint_serves({'data': [
        {'id': 'rsi-driver-base', 'max_model_len': 4096},
        {'id': 'rsi-driver', 'max_model_len': 1024}]}, driver)
    assert not service.endpoint_serves({'data': [
        {'id': 'rsi-driver-base', 'max_model_len': None},
        {'id': 'rsi-driver', 'max_model_len': None}]}, driver)


def test_a_generation_is_bound_to_the_driver_that_serves_its_adapter(tmp_path):
    adapter = adapter_dir(tmp_path / 'a')
    section = section_for(tmp_path, adapter=adapter)
    state = self_iteration.resolve_generation(section)
    host = host_for(tmp_path / 'runs/r0')
    self_iteration.begin(host, section, state)
    base = state['generation']['weights']['base']['path']
    served = {'lease_id': 'L1', 'weight_dir': base, 'serve_url': 'http://unit:8000/v1',
              'adapter_dir': str(adapter), 'adapter_rank': 16, 'served_model_name': 'rsi-driver'}
    self_iteration.attach_driver(host, SimpleNamespace(served_model=lambda: served), state)
    event, fields = host.journal.events[-1]
    assert event == 'self_iteration_driver_attached'
    assert fields['served_model'] == 'rsi-driver' and fields['adapter_dir'] == str(adapter)
    assert fields['adapter_sha256'] == path_identity(adapter)['sha256']
    assert fields['base_revision'] == '1d4bf0f2'
    # A Driver serving the bare base cannot stand in for this generation.
    with pytest.raises(ValueError, match='must serve the generation adapter'):
        self_iteration.attach_driver(host, SimpleNamespace(
            served_model=lambda: {**served, 'adapter_dir': None}), state)


def test_an_adapter_generation_requires_the_managed_driver(tmp_path):
    state = self_iteration.resolve_generation(section_for(tmp_path))
    driver = AgentDriverSpec(kind='local_serve', base_url='http://x/v1', model='m')
    with pytest.raises(ValueError, match='managed Driver service'):
        self_iteration.check_driver(state, managed=False, driver=driver)
    self_iteration.check_driver(state, managed=True, driver=driver)


def test_a_kept_reference_promotes_nothing_and_stores_no_base(tmp_path):
    """An adapter chain whose Agent kept the pristine base: not a refusal, not a promotion.

    Before, ``always`` promotion handed the reference (the base model) to
    ``validate_adapter``, which refused it as full weights and failed the run.
    """
    section = section_for(tmp_path)
    state = self_iteration.resolve_generation(section)
    host = host_for(tmp_path / 'runs/parent')
    self_iteration.begin(host, section, state)
    record = self_iteration.promote(
        host, section, state, {'ok': True, 'selected_attempt_id': 'ref-1', 'selected_reference_id': 'pristine_model'},
        tmp_path / 'base/snapshots/1d4bf0f2', provenance={})
    assert record['promoted'] is False and record['selected_reference_id'] == 'pristine_model'
    assert 'no improvement' in record['reason']
    assert not (host.run_dir / 'self_iteration/generation').exists(), 'the base is never stored'
