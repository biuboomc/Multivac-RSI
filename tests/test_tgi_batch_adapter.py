"""Real CPU executor with a stub TGI launcher; no library claims.

The shape is tests/test_mlx_lm_batch_adapter.py's. What is specific here is
that TGI has no Python API, so the worker starts a server and speaks HTTP to
it -- and therefore the stub is a launcher executable rather than an importable
module. It serves exactly what the real one served on the pinned digest:
``/health`` 200 with an empty body, and ``/generate`` returning
``generated_text`` plus ``details`` whose ``prefill`` is populated only when
``decoder_input_details`` is set.

These stub TGI, so none of them can see anything that needs TGI itself.
"""
import json
import stat

import pytest

from loopback_ports import a_free_port
from multivac_rsi.candidate import Candidate, CandidateKind
from multivac_rsi.inference_runtime import inference_adapter_from_config
from test_configured_training import prepared  # noqa: F401  (fixture)


LAUNCHER = '''#!/usr/bin/env python3
"""Stub text-generation-launcher: the real one's wire shape, no model."""
import http.server, json, os, sys

# The real launcher needs LD_LIBRARY_PATH out of server_env or it dies at exec
# with libpython3.11.so.1.0 missing, so the stub refuses to start without the
# environment it was configured with.
assert os.environ.get('TGI_STUB_LIBRARY_PATH') == 'given', 'server_env did not reach the launcher'
args = sys.argv[1:]
options = {args[i]: args[i + 1] for i in range(0, len(args) - 1, 2) if args[i].startswith('--')}
assert '--model-id' in options, options
# The real launcher is handed the checkpoint directory, so the stub reads it.
assert open(options['--model-id'] + '/model.safetensors', 'rb').read() == b'base'
assert options['--hostname'] == '127.0.0.1', options
PORT = int(options['--port'])
EXTRA = [a for a in args if a.startswith('--') and a not in ('--model-id', '--port', '--hostname')]


class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        # 200 with an EMPTY body, which is what the real one answers.
        self.send_response(200 if self.path == '/health' else 404)
        self.end_headers()

    def do_POST(self):
        payload = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        parameters = payload['parameters']
        assert parameters['details'] is True, parameters
        words = payload['inputs'].split()
        # Both halves, as the fifth smoke run measured them: the request flag
        # AND the launcher's --enable-prefill-logprobs. Either one alone gives
        # an empty prefill on 3.3.4.
        prefill = ([{'id': len(w), 'text': w} for w in words]
                   if parameters.get('decoder_input_details')
                   and '--enable-prefill-logprobs' in args else [])
        body = {'generated_text': 'words:%d' % len(words),
                'details': {'finish_reason': 'eos_token',
                            'generated_tokens': min(len(words) + 1, parameters['max_new_tokens']),
                            'prefill': prefill, 'seed': None, 'tokens': []}}
        raw = json.dumps(body).encode()
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def log_message(self, *a):
        pass


import importlib.util

print('EXTRA_ARGS ' + ' '.join(EXTRA), flush=True)
# What the shards would inherit: the real router passes its environment on.
print('TRITON %s %s' % (os.environ.get('TRITON_CACHE_MANAGER') or 'none',
                        'found' if importlib.util.find_spec('triton_same_directory') else 'missing'),
      flush=True)
http.server.HTTPServer(('127.0.0.1', PORT), Handler).serve_forever()
'''

TOKENIZER = '''class _Tokenizer:
    """One word becomes one token, whose id is the word's length."""

    def __init__(self,path):self.path=path

    def __call__(self,text,add_special_tokens=False):
        return {'input_ids':[len(word) for word in text.split()]}

    def apply_chat_template(self,messages,tokenize=False,add_generation_prompt=True,**kwargs):
        return '<user thinking=%s>%s</user>'%(kwargs.get('enable_thinking'),messages[0]['content'])


class AutoTokenizer:
    @staticmethod
    def from_pretrained(path):return _Tokenizer(path)
'''


def _free_port():
    """A port the kernel just said was free -- which is the most this one can get.

    Three other agents run tests on this host, so a port derived from a constant
    would collide with theirs rather than with mine. What this cannot do is keep
    the port: the launcher is started inside the adapter under test, so unlike
    the servers in loopback_ports there is nothing here that could retry on a
    fresh port. The consolation is that losing it fails loudly rather than
    quietly -- plugins/multivac-rsi-inferencers-builtin/src/multivac_rsi_inferencers_builtin/tgi.py checks the launcher's poll()
    during startup and raises "tgi launcher exited during startup" -- instead of
    the silent stranger that cost test_driver_file_bridge_relay.py a
    thirty-second mystery on 2026-11-20.
    """
    return a_free_port()


@pytest.fixture
def batch(prepared, tmp_path):  # noqa: F811
    host, _, refs, _ = prepared
    package = tmp_path / 'tgi-fixture'
    (package / 'transformers').mkdir(parents=True)
    (package / 'transformers/__init__.py').write_text(TOKENIZER)
    info = package / 'text_generation_server-2.0.5.dev0.dist-info'
    info.mkdir()
    (info / 'METADATA').write_text(
        'Metadata-Version: 2.1\nName: text-generation-server\nVersion: 2.0.5.dev0\n')
    launcher = tmp_path / 'stub-text-generation-launcher'
    launcher.write_text(LAUNCHER)
    launcher.chmod(launcher.stat().st_mode | stat.S_IEXEC | stat.S_IXGRP | stat.S_IXOTH)
    config = {'adapter': 'tgi', 'version': '2.0.5.dev0',
              'lease': {'image': 'cpu-label', 'gpu': 0, 'cpu': 1, 'mem_gb': 1, 'timeout_s': 60},
              'env': {'PYTHONPATH': str(package)},
              'launcher': str(launcher),
              'launcher_args': ['--max-input-tokens', '512', '--enable-prefill-logprobs'],
              'server_env': {'TGI_STUB_LIBRARY_PATH': 'given'},
              'port': _free_port(),
              'ready_timeout_s': 60, 'request_timeout_s': 30,
              'sampling': {'max_new_tokens': 8},
              'chat': {'template_kwargs': {'enable_thinking': False}},
              'required_input_types': ['text']}
    candidate = Candidate.new(CandidateKind.WEIGHTS, [refs['model']])
    items = host.artifacts.add_text(json.dumps({'items': [{'id': 'one', 'prompt': 'hello there'},
                                                          {'id': 'two', 'prompt': 'world'}]}), 'items.json')
    return host, candidate, items, config, launcher


def test_batch_uses_target_identity_and_the_rendered_prompt(batch):
    host, candidate, items, config, _ = batch
    adapter = inference_adapter_from_config(config)
    result = adapter.run(candidate, items, service=host.agent_context().infer, artifacts=host.artifacts)
    assert result.ok, result.exec.stderr[-2000:]
    output = adapter.project_outputs(result, artifacts=host.artifacts)
    assert output['schema_version'] == 'multivac_rsi.tgi_batch.v1'
    assert output['model_sha256'] == candidate.artifacts[0].sha256
    assert output['items_sha256'] == items.sha256 and output['protocol_sha256'] == adapter.protocol_sha256
    assert output['dependency_versions'] == {'text-generation-server': '2.0.5.dev0'}
    assert [row['id'] for row in output['predictions']] == ['one', 'two']
    # The chat template is the checkpoint's, so the prompt is one rendered user
    # message: three words for the first item and two for the second.
    assert [row['prompt_tokens'] for row in output['predictions']] == [3, 2]
    for row in output['predictions']:
        value, = row['outputs']
        assert value['text'] == 'words:%d' % row['prompt_tokens']
        assert value['finish_reason'] == 'eos_token'
        assert value['tokens'] == min(row['prompt_tokens'] + 1, 8)
    # The configured launcher arguments reach the launcher, and the only ones
    # it is given beyond them are the three the contract binds.
    assert 'EXTRA_ARGS --max-input-tokens' in result.exec.stdout
    assert result.receipt.role.value == 'infer' and result.receipt.usage.wall_s > 0
    assert all(live.rec.state.terminal for live in host.gateway._live.values())


def test_raw_prompts_are_sent_as_given(batch):
    host, candidate, items, config, _ = batch
    adapter = inference_adapter_from_config({**config, 'chat': None})
    result = adapter.run(candidate, items, service=host.agent_context().infer, artifacts=host.artifacts)
    assert result.ok, result.exec.stderr[-2000:]
    output = adapter.project_outputs(result, artifacts=host.artifacts)
    assert [row['prompt_tokens'] for row in output['predictions']] == [2, 1]


def test_a_launcher_that_never_answers_health_fails_the_run(batch):
    """The readiness wait is bounded. An unbounded one would hold the unit --
    and a GPU -- for the whole lease while reporting nothing."""
    host, candidate, items, config, launcher = batch
    launcher.write_text('#!/usr/bin/env python3\nimport time\ntime.sleep(600)\n')
    adapter = inference_adapter_from_config({**config, 'ready_timeout_s': 5})
    result = adapter.run(candidate, items, service=host.agent_context().infer, artifacts=host.artifacts)
    assert not result.ok
    assert 'tgi did not become ready' in result.exec.stderr


def test_the_configured_server_environment_reaches_the_launcher(batch):
    """Not decoration: the real launcher dies at exec without LD_LIBRARY_PATH,
    because the platform runs the worker's argv over ssh into the pod and an
    ssh session carries none of the image's declared environment.
    """
    host, candidate, items, config, _ = batch
    adapter = inference_adapter_from_config({**config, 'server_env': {}})
    result = adapter.run(candidate, items, service=host.agent_context().infer, artifacts=host.artifacts)
    assert not result.ok
    assert 'tgi launcher exited during startup' in result.exec.stderr
    assert 'server_env did not reach the launcher' in result.exec.stdout


def test_a_launcher_that_exits_during_startup_is_reported(batch):
    host, candidate, items, config, launcher = batch
    launcher.write_text('#!/usr/bin/env python3\nimport sys\nsys.exit(3)\n')
    adapter = inference_adapter_from_config(config)
    result = adapter.run(candidate, items, service=host.agent_context().infer, artifacts=host.artifacts)
    assert not result.ok
    assert 'tgi launcher exited during startup' in result.exec.stderr


def test_a_launcher_not_asked_for_prefill_logprobs_fails_the_run(batch):
    """The measured half of the fifth smoke run: TGI answers the request, and
    without --enable-prefill-logprobs there is nothing to align the prompt
    against. A skipped check must fail rather than pass quietly.
    """
    host, candidate, items, config, _ = batch
    adapter = inference_adapter_from_config({**config, 'launcher_args': ['--max-input-tokens', '512']})
    result = adapter.run(candidate, items, service=host.agent_context().infer, artifacts=host.artifacts)
    assert not result.ok
    assert 'decoder_input_details did not take effect' in result.exec.stderr


def test_an_empty_prefill_is_refused_rather_than_silently_unchecked(batch):
    """The other half: a server that drops the request flag's effect."""
    host, candidate, items, config, launcher = batch
    launcher.write_text(LAUNCHER.replace(
        "if parameters.get('decoder_input_details')", "if False"))
    adapter = inference_adapter_from_config(config)
    result = adapter.run(candidate, items, service=host.agent_context().infer, artifacts=host.artifacts)
    assert not result.ok
    assert 'decoder_input_details did not take effect' in result.exec.stderr


def test_a_prompt_the_server_counted_differently_fails_the_run(batch):
    host, candidate, items, config, launcher = batch
    launcher.write_text(LAUNCHER.replace("for w in words]", "for w in words + ['extra']]"))
    adapter = inference_adapter_from_config(config)
    result = adapter.run(candidate, items, service=host.agent_context().infer, artifacts=host.artifacts)
    assert not result.ok
    assert 'inference prompt alignment differs' in result.exec.stderr


def test_the_same_directory_cache_manager_reaches_the_launchers_environment(batch):
    """TGI's shards are started by the Rust router, so the only environment
    they can inherit is the one the worker handed the launcher. Exporting the
    manager into the worker's own os.environ, which is what the SGLang adapter
    does, would never arrive.
    """
    host, candidate, items, config, _ = batch
    native = inference_adapter_from_config(config)
    adapter = inference_adapter_from_config({**config, 'triton_cache_manager': 'same_directory'})
    assert adapter.protocol_sha256 != native.protocol_sha256, 'it changes what runs'
    result = adapter.run(candidate, items, service=host.agent_context().infer, artifacts=host.artifacts)
    assert result.ok, result.exec.stderr[-2000:]
    assert 'TRITON triton_same_directory:SameDirectoryFileCacheManager found' in result.exec.stdout


def test_the_cache_manager_is_left_alone_by_default(batch):
    host, candidate, items, config, _ = batch
    adapter = inference_adapter_from_config(config)
    result = adapter.run(candidate, items, service=host.agent_context().infer, artifacts=host.artifacts)
    assert result.ok, result.exec.stderr[-2000:]
    assert 'TRITON none missing' in result.exec.stdout


def test_an_unknown_cache_manager_is_refused(batch):
    _host, _candidate, _items, config, _ = batch
    with pytest.raises(ValueError, match='native or same_directory'):
        inference_adapter_from_config({**config, 'triton_cache_manager': '/tmp/triton-cache'})


def test_the_launcher_may_not_rebind_the_model_or_the_address(batch):
    _host, _candidate, _items, config, _ = batch
    for argument in ('--model-id', '--port', '--hostname'):
        with pytest.raises(ValueError, match='bound to the submitted checkpoint'):
            inference_adapter_from_config(
                {**config, 'launcher_args': [argument, 'elsewhere']})


def test_parameters_this_protocol_owns_are_refused(batch):
    _host, _candidate, _items, config, _ = batch
    for name in ('details', 'decoder_input_details', 'best_of', 'seed', 'return_full_text'):
        with pytest.raises(ValueError, match='bound by this protocol'):
            inference_adapter_from_config(
                {**config, 'sampling': {'max_new_tokens': 8, name: True}})


def test_several_greedy_samples_are_refused(batch):
    _host, _candidate, _items, config, _ = batch
    with pytest.raises(ValueError, match='do_sample true'):
        inference_adapter_from_config({**config, 'sampling': {'max_new_tokens': 8, 'n': 3}})


def test_a_relative_launcher_path_is_refused(batch):
    _host, _candidate, _items, config, _ = batch
    with pytest.raises(ValueError, match='absolute path'):
        inference_adapter_from_config({**config, 'launcher': 'text-generation-launcher'})


def test_a_dependency_version_that_moved_fails_the_run(batch):
    host, candidate, items, config, _ = batch
    adapter = inference_adapter_from_config({**config, 'version': '2.0.6.dev0'})
    result = adapter.run(candidate, items, service=host.agent_context().infer, artifacts=host.artifacts)
    assert not result.ok
    assert 'inference dependency version differs' in result.exec.stderr


def test_an_unknown_configuration_field_is_refused(batch):
    _host, _candidate, _items, config, _ = batch
    with pytest.raises(ValueError, match='unknown TGI inference configuration fields'):
        inference_adapter_from_config({**config, 'engine_args': {'dtype': 'bfloat16'}})
