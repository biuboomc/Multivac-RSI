"""A run may offer several training or inference libraries; one job names one.

The choice is configuration: ``alternative_adapters`` lists further complete
adapter configurations, each with its own lease image and dependency pins. A
library outside that set is refused by name, and the job's own record says which
library (and which image) produced the result.
"""
import hashlib, json, sys

import pytest
from conftest import make_task

from multivac_rsi.compute.backends.local import LocalProcessBackend
from multivac_rsi.framework_images import verify_run_images
from multivac_rsi.host import Host
from multivac_rsi.inference_launch import configured_inference_adapters, parse_inference_launch
from multivac_rsi.task_actions import TaskActionError
from multivac_rsi.training_action import TrainingAction
from multivac_rsi.training_launch import (configured_training_adapters, configured_training_policies,
                                     parse_training_launch)
from multivac_rsi.training_runtime import default_training_registry


METHOD = '''import argparse,json,pathlib
p=argparse.ArgumentParser()
p.add_argument('--model');p.add_argument('--recipe');p.add_argument('--output');a=p.parse_args()
steps=json.loads(pathlib.Path(a.recipe).read_text())['steps']
out=pathlib.Path(a.output);out.mkdir(parents=True)
(out/'config.json').write_text('{}');(out/'model.safetensors').write_text('method:%d'%steps)
'''

PROGRAM = '''import argparse,json,pathlib
p=argparse.ArgumentParser()
for name in ('--model','--data','--recipe','--output'):p.add_argument(name)
a=p.parse_args()
steps=json.loads(pathlib.Path(a.recipe).read_text())['steps']
out=pathlib.Path(a.output);out.mkdir(parents=True)
(out/'config.json').write_text('{}');(out/'model.safetensors').write_text('pinned:%d'%steps)
'''

# Two libraries in one run, each with its own image, so the recorded image
# distinguishes them as well as the recorded adapter name.
METHOD_IMAGE = 'cpu-label-method'
PINNED_IMAGE = 'cpu-label-pinned'


@pytest.fixture
def two_libraries(tmp_path):
    task = make_task(strict=False, train_gpu=0, extra={'service_only_roles': ['train']})
    host = Host.create(task, LocalProcessBackend(tmp_path / 'units'), tmp_path / 'run')
    base = tmp_path / 'model'
    base.mkdir()
    (base / 'config.json').write_text('{}')
    (base / 'model.safetensors').write_bytes(b'initial')
    bundle = host.workspace / 'methods/one'
    bundle.mkdir(parents=True)
    (bundle / 'run.py').write_text(METHOD)
    (bundle / 'train.jsonl').write_text('{"messages":[]}\n')
    program = tmp_path / 'trusted' / 'train.py'
    program.parent.mkdir()
    program.write_text(PROGRAM)
    launch = {
        'adapter_config': {
            'adapter': 'python_method', 'algorithm': 'custom-research', 'entrypoint': 'run.py',
            'python': sys.executable, 'output_subdir': 'final_model',
            'lease': {'image': METHOD_IMAGE, 'gpu': 0, 'cpu': 1, 'mem_gb': 1, 'timeout_s': 60},
            'required_output_files': ['config.json'], 'nonempty_output_globs': ['*.safetensors'],
        },
        'recipe': {'steps': 1}, 'mutable_fields': ['/steps'],
        'alternative_adapters': [{
            'adapter_config': {
                'adapter': 'pinned_program', 'algorithm': 'lora_sft', 'program': str(program),
                'program_sha256': hashlib.sha256(PROGRAM.encode()).hexdigest(), 'python': sys.executable,
                'lease': {'image': PINNED_IMAGE, 'gpu': 0, 'cpu': 1, 'mem_gb': 1, 'timeout_s': 60},
                'data_required_files': ['train.jsonl'], 'required_output_files': ['config.json'],
                'nonempty_output_globs': ['*.safetensors'],
            },
            # Its own vocabulary: this library's authority is its own recipe.
            'recipe': {'steps': 5}, 'mutable_fields': ['/steps'],
        }],
    }
    try:
        yield host, host.artifacts.add_path(base), launch
    finally:
        host.close()


def _action(host, model, launch):
    registry = default_training_registry()
    adapters = configured_training_adapters(launch, registry)
    policies = configured_training_policies(launch)
    default = launch['adapter_config']['adapter']
    return TrainingAction(adapter=adapters[default], adapters=adapters, policy=policies[default],
                          policies=policies, service=host.agent_context().train, artifacts=host.artifacts,
                          model=model, workroot=host.workspace,
                          data_roots=('methods',), run_dir=host.run_dir / 'control/training',
                          journal=host.trajectory_journal(), startup_authority={'fixture': 'libraries'})


def _submit(host, action, request, identifier):
    (host.workspace / 'request.json').write_text(json.dumps(request))
    action.submit({'path': 'request.json', 'request_id': identifier})
    return action.call('wait', {'job_id': identifier, 'timeout_s': 60})


def test_each_job_runs_the_library_it_named_and_its_record_says_which(two_libraries):
    host, model, launch = two_libraries
    action = _action(host, model, launch)
    host.bind_training_action(action)
    assert sorted(action.adapters) == ['pinned_program', 'python_method']

    # No adapter named: the configured default.
    default = _submit(host, action, {'data_path': 'methods/one', 'changes': {}}, 'default')
    assert default['state'] == 'completed'
    assert default['adapter'] == 'python_method' and default['adapter_image'] == METHOD_IMAGE

    # The permitted alternative, named per request.
    chosen = _submit(host, action, {'data_path': 'methods/one', 'adapter': 'pinned_program',
                                    'changes': {}}, 'chosen')
    assert chosen['state'] == 'completed'
    assert chosen['adapter'] == 'pinned_program' and chosen['adapter_image'] == PINNED_IMAGE

    # The two libraries really produced the two results.
    produced = {name: (host.artifacts.resolve(action.candidate_for_job(name).artifacts[0])
                       / 'model.safetensors').read_text() for name in ('default', 'chosen')}
    # Each library's own base recipe governed its own job: 1 for the default,
    # 5 for the alternative that configured its own recipe.
    assert produced == {'default': 'method:1', 'chosen': 'pinned:5'}

    # A reader of the run's own files can tell which library produced each.
    for identifier, adapter, image in (('default', 'python_method', METHOD_IMAGE),
                                       ('chosen', 'pinned_program', PINNED_IMAGE)):
        state = json.loads((host.run_dir / 'control/training' / identifier / 'state.json').read_text())
        assert state['adapter'] == adapter and state['adapter_image'] == image

    # The same inputs under a different library are a different job, not a
    # cache hit on the first one's binding.
    assert default['plan_sha256'] != chosen['plan_sha256']


def test_a_library_the_run_did_not_permit_is_refused_by_name(two_libraries):
    host, model, launch = two_libraries
    action = _action(host, model, launch)
    (host.workspace / 'request.json').write_text(
        json.dumps({'data_path': 'methods/one', 'adapter': 'llamafactory', 'changes': {}}))
    with pytest.raises(TaskActionError) as refusal:
        action.submit({'path': 'request.json', 'request_id': 'refused'})
    message = str(refusal.value)
    # Refused by name, and told what it may use -- never silently defaulted.
    assert 'llamafactory' in message and 'python_method' in message and 'pinned_program' in message
    assert not (host.run_dir / 'control/training/refused').exists()


def test_describe_publishes_the_permitted_set_so_the_agent_can_choose(two_libraries):
    host, model, launch = two_libraries
    action = _action(host, model, launch)
    described = action.describe()
    assert sorted(described['permitted_libraries']) == ['pinned_program', 'python_method']
    assert described['adapter'] == 'python_method'
    assert described['request_schema']['properties']['adapter']['enum'] == ['pinned_program', 'python_method']


def test_the_permitted_set_is_configuration_and_rejects_a_repeated_library(tmp_path):
    base = {'adapter_config': {'adapter': 'python_method', 'lease': {'image': 'i'}},
            'recipe': {}, 'model': {'path': 'm', 'sha256': 'a' * 64}}
    alt = {'adapter_config': {'adapter': 'trl'}}
    parsed = parse_training_launch({**base, 'alternative_adapters': [alt]}, tmp_path)
    assert [item['adapter_config']['adapter'] for item in parsed['alternative_adapters']] == ['trl']
    # A run that lists nothing extra still parses, with an empty permitted extra set.
    assert parse_training_launch(base, tmp_path)['alternative_adapters'] == []
    with pytest.raises(ValueError, match='permitted twice'):
        parse_training_launch({**base, 'alternative_adapters': [
            {'adapter_config': {'adapter': 'python_method'}}]}, tmp_path)
    with pytest.raises(ValueError, match='permitted twice'):
        parse_training_launch({**base, 'alternative_adapters': [alt, alt]}, tmp_path)
    with pytest.raises(ValueError, match='must select an adapter'):
        parse_training_launch({**base, 'alternative_adapters': [{'adapter_config': {'lease': {}}}]}, tmp_path)
    with pytest.raises(ValueError, match='must be a list'):
        parse_training_launch({**base, 'alternative_adapters': alt}, tmp_path)
    # An alternative's own recipe policy is checked at startup, not at use.
    with pytest.raises(ValueError, match='canonical JSON pointers'):
        parse_training_launch({**base, 'alternative_adapters': [
            {**alt, 'recipe': {}, 'mutable_fields': ['steps']}]}, tmp_path)
    with pytest.raises(ValueError, match='may set recipe and mutable_fields'):
        parse_training_launch({**base, 'alternative_adapters': [{**alt, 'unknown': 1}]}, tmp_path)


def test_inference_permitted_set_builds_every_configured_library(tmp_path):
    lease = {'image': 'img', 'gpu': 1, 'cpu': 2, 'mem_gb': 8, 'disk_gb': 20, 'timeout_s': 60}
    launch = {'adapter_config': {'adapter': 'vllm_batch', 'version': '0.1.0', 'lease': lease},
              'alternative_adapters': [
                  {'adapter_config': {'adapter': 'sglang', 'version': '0.2.0', 'lease': lease}},
                  {'adapter_config': {'adapter': 'lmdeploy', 'version': '0.3.0', 'lease': lease}}],
              'models': {'base': {'path': 'm', 'sha256': 'b' * 64}}}
    parsed = parse_inference_launch(launch, tmp_path)
    assert [item['adapter_config']['adapter']
            for item in parsed['alternative_adapters']] == ['sglang', 'lmdeploy']
    from multivac_rsi.inference_runtime import default_inference_registry
    adapters = configured_inference_adapters(parsed, default_inference_registry())
    assert sorted(adapters) == ['lmdeploy', 'sglang', 'vllm_batch']
    assert all(name == adapter.capabilities().name for name, adapter in adapters.items())
    with pytest.raises(ValueError, match='permitted twice'):
        parse_inference_launch({**launch, 'alternative_adapters': [
            {'adapter_config': {'adapter': 'vllm_batch'}}]}, tmp_path)


def _receipt(entries):
    return {'schema_version': 1, 'images': entries}


def _image_entry(role, adapter, digest, package, version):
    return {'kind': 'prebuilt', 'role': role, 'adapter': adapter,
            'image': 'registry.example/x@sha256:' + digest * 64, 'python': '/usr/bin/python3',
            'version_package': package, 'packages': {package: version}}


def test_every_permitted_library_is_checked_against_its_own_prepared_image():
    receipt = _receipt([_image_entry('train', 'llamafactory', 'a', 'llamafactory', '0.9.3'),
                        _image_entry('train', 'trl', 'b', 'trl', '0.17.1')])
    good = {'adapter_config': {'adapter': 'llamafactory', 'version': '0.9.3', 'python': '/usr/bin/python3',
                               'lease': {'image': 'registry.example/x@sha256:' + 'a' * 64}},
            'alternative_adapters': [{'adapter_config': {
                'adapter': 'trl', 'version': '0.17.1', 'python': '/usr/bin/python3',
                'lease': {'image': 'registry.example/x@sha256:' + 'b' * 64}}}]}
    verify_run_images(receipt, training=good, inference={}, evaluation=None)

    # Without the alternative the run leaves a prepared image unselected: the
    # permitted set and the probed images must agree exactly.
    with pytest.raises(ValueError, match='no matching selected adapter'):
        verify_run_images(receipt, training={'adapter_config': good['adapter_config']},
                          inference={}, evaluation=None)

    # An alternative pointing at the wrong image is refused, exactly as the
    # default adapter would be.
    swapped = {'adapter_config': good['adapter_config'],
               'alternative_adapters': [{'adapter_config': {
                   **good['alternative_adapters'][0]['adapter_config'],
                   'lease': {'image': 'registry.example/x@sha256:' + 'a' * 64}}}]}
    with pytest.raises(ValueError, match='train image differs'):
        verify_run_images(receipt, training=swapped, inference={}, evaluation=None)

    # And so is one whose declared version differs from the probed image.
    stale = {'adapter_config': good['adapter_config'],
             'alternative_adapters': [{'adapter_config': {
                 **good['alternative_adapters'][0]['adapter_config'], 'version': '0.16.0'}}]}
    with pytest.raises(ValueError, match='train dependency versions differ'):
        verify_run_images(receipt, training=stale, inference={}, evaluation=None)


def test_permitted_adapters_requires_the_default_and_honest_keys():
    from multivac_rsi.adapters import permitted_adapters

    class Fake:
        def __init__(self, name):
            self.name = name

        def capabilities(self):
            return type('C', (), {'name': self.name})()

    one, two = Fake('a'), Fake('b')
    assert permitted_adapters(one, None, kind='training') == {'a': one}
    assert permitted_adapters(one, {'a': one, 'b': two}, kind='training') == {'a': one, 'b': two}
    with pytest.raises(ValueError, match='must be among the permitted'):
        permitted_adapters(one, {'b': two}, kind='training')
    with pytest.raises(ValueError, match='differs from its capability identity'):
        permitted_adapters(one, {'a': one, 'wrong': two}, kind='inference')


def test_each_library_keeps_its_own_recipe_vocabulary(two_libraries):
    """One base recipe cannot be the authority for two libraries."""
    host, model, launch = two_libraries
    action = _action(host, model, launch)
    described = action.describe()['permitted_libraries']
    assert described['python_method']['base_recipe'] == {'steps': 1}
    assert described['pinned_program']['base_recipe'] == {'steps': 5}
    assert (described['python_method']['recipe_policy_sha256']
            != described['pinned_program']['recipe_policy_sha256'])

    # A field outside the selected library's own mutable_fields is refused,
    # the way TrainingRecipePolicy refuses an out-of-scope pointer.
    (host.workspace / 'request.json').write_text(json.dumps(
        {'data_path': 'methods/one', 'adapter': 'pinned_program', 'changes': {'/learning_rate': 1}}))
    with pytest.raises(TaskActionError, match='canonical JSON pointers'):
        action.submit({'path': 'request.json', 'request_id': 'outside'})


def test_a_permitted_library_without_its_own_recipe_inherits_the_run_policy(two_libraries):
    host, model, launch = two_libraries
    inherited = {**launch, 'alternative_adapters': [
        {'adapter_config': launch['alternative_adapters'][0]['adapter_config']}]}
    policies = configured_training_policies(inherited)
    assert policies['pinned_program'].sha256 == policies['python_method'].sha256
