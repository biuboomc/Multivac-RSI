"""Unit and protocol contract tests for ManagedOllamaService, ollama_launcher, and ollama_bound_probe."""
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

import pytest

from multivac_rsi.agent_driver import AgentDriverSpec
from multivac_rsi.driver_services.reviewed_bounds import ReviewedContextBound
from multivac_rsi.plugin_reference import resolve
from multivac_rsi_serving_builtin.ollama import ManagedOllamaService
from multivac_rsi_serving_builtin.ollama_bound_probe import probe as run_bound_probe
from multivac_rsi_serving_builtin.ollama_launcher import parse_num_ctx, resolve_gguf_path

IMAGE = 'registry.example/project/ollama@sha256:' + '3' * 64


FAKE_OLLAMA_BIN = '''#!/usr/bin/env python3
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import os
from pathlib import Path
import re
import sys

cmd = sys.argv[1] if len(sys.argv) > 1 else ''
models_dir = Path(os.environ['OLLAMA_MODELS'])
models_dir.mkdir(parents=True, exist_ok=True)
state_file = models_dir / 'models.json'

if cmd == 'create':
    name = sys.argv[2]
    mf_path = Path(sys.argv[sys.argv.index('-f') + 1])
    text = mf_path.read_text(encoding='utf-8')
    m_ctx = re.search(r'PARAMETER\\s+num_ctx\\s+(\\d+)', text)
    m_from = re.search(r'FROM\\s+(.+)', text)
    assert m_ctx and m_from, text
    assert Path(m_from.group(1).strip()).is_file()
    state = json.loads(state_file.read_text()) if state_file.is_file() else {}
    state[name] = {'num_ctx': int(m_ctx.group(1)), 'modelfile': text}
    state_file.write_text(json.dumps(state))
    print('success')
    sys.exit(0)

if cmd == 'serve':
    host_port = os.environ.get('OLLAMA_HOST', '127.0.0.1:11434')
    host, port_s = host_port.rsplit(':', 1)
    port = int(port_s)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _json(self, code, obj):
            raw = json.dumps(obj).encode('utf-8')
            self.send_response(code)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            state = json.loads(state_file.read_text()) if state_file.is_file() else {}
            if self.path == '/api/version':
                self._json(200, {'version': '0.40.13'})
            elif self.path == '/api/tags':
                self._json(200, {'models': [{'name': k + ':latest', 'model': k + ':latest'} for k in state]})
            elif self.path == '/v1/models':
                self._json(200, {'object': 'list', 'data': [{'id': k + ':latest', 'object': 'model'} for k in state]})
            else:
                self._json(404, {'error': 'not found'})

        def do_POST(self):
            length = int(self.headers.get('Content-Length') or 0)
            body = json.loads(self.rfile.read(length).decode('utf-8')) if length else {}
            state = json.loads(state_file.read_text()) if state_file.is_file() else {}
            if self.path == '/api/show':
                name = body.get('name', '').removesuffix(':latest')
                info = state.get(name)
                if not info:
                    self._json(404, {'error': 'model not found'})
                    return
                self._json(200, {
                    'parameters': f"num_ctx                        {info['num_ctx']}",
                    'details': {'format': 'gguf', 'family': 'qwen2', 'parameter_size': '630.17M', 'runner': 'llamacpp'},
                })
            elif self.path == '/v1/chat/completions':
                model = body.get('model', '').removesuffix(':latest')
                info = state.get(model)
                if not info:
                    self._json(404, {'error': {'message': 'model not found'}})
                    return
                ctx = info['num_ctx']
                msgs = body.get('messages') or []
                tokens = sum(len(str(m.get('content') or '').split()) + 4 for m in msgs)
                if tokens > ctx:
                    self._json(400, {'error': {
                        'message': f'request ({tokens} tokens) exceeds the available context size ({ctx} tokens), try increasing it',
                        'type': 'invalid_request_error', 'param': None, 'code': None,
                    }})
                    return
                max_t = int(body.get('max_tokens') or 16)
                self._json(200, {
                    'id': 'chatcmpl-test', 'object': 'chat.completion', 'model': model,
                    'choices': [{'index': 0, 'message': {'role': 'assistant', 'content': 'OK'}, 'finish_reason': 'length'}],
                    'usage': {'prompt_tokens': tokens, 'completion_tokens': min(1, max_t), 'total_tokens': tokens + min(1, max_t)},
                })
            else:
                self._json(404, {'error': 'not found'})

    ThreadingHTTPServer.allow_reuse_address = True
    ThreadingHTTPServer((host, port), Handler).serve_forever()
'''


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(('127.0.0.1', 0))
        return s.getsockname()[1]


def test_entry_point_resolves_managed_ollama():
    entries = resolve('multivac_rsi.driver_services', ['managed-ollama'])
    assert len(entries) == 1
    assert entries[0].load() is ManagedOllamaService


def test_managed_ollama_argv_reserved_args_and_endpoint_serves(tmp_path):
    svc = ManagedOllamaService(
        image=IMAGE, model_source=tmp_path, runtime_source_root=tmp_path,
        context=1024, output_allowance=128, ttl_s=300, gpu=0, cpu=4, mem_gb=8, port=11434,
    )
    assert svc.runtime_packages() == ('multivac_rsi_serving_builtin',)
    assert svc.supports_adapter_reload is False
    driver = AgentDriverSpec(kind='local_serve', base_url='http://pending/v1', model='qwen-gguf')
    argv = svc.server_argv(
        driver=driver, weights='/job/model', adapter=None,
        environment={'PYTHONPATH': '/job/runtime'}, runtime={'PYTHONPATH': '/job/runtime'},
    )
    assert argv[:3] == ['env', 'PYTHONPATH=/job/runtime', '/usr/local/bin/python']
    assert 'multivac_rsi_serving_builtin.ollama_launcher' in argv
    assert argv[argv.index('--context-length') + 1] == '1024'
    assert argv[argv.index('--served-model-name') + 1] == 'qwen-gguf'
    assert argv[argv.index('--num-gpu') + 1] == '0'
    assert argv[argv.index('--num-thread') + 1] == '4'

    assert svc.endpoint_serves({'data': [{'id': 'qwen-gguf', 'max_model_len': 1024}]}, driver)
    assert not svc.endpoint_serves({'data': [{'id': 'qwen-gguf', 'max_model_len': 2048}]}, driver)
    assert not svc.endpoint_serves({'data': [{'id': 'other', 'max_model_len': 1024}]}, driver)

    for bad in (['--context-length', '9999'], ['--served-model-name', 'x'], ['--weights', '/x'], ['--num-gpu', '1']):
        with pytest.raises(ValueError, match='cannot override'):
            ManagedOllamaService(
                image=IMAGE, model_source=tmp_path, runtime_source_root=tmp_path,
                context=1024, output_allowance=128, ttl_s=300, server_args=bad,
            )


def test_resolve_gguf_path_and_parse_num_ctx(tmp_path):
    gguf_dir = tmp_path / 'model'
    gguf_dir.mkdir()
    with pytest.raises(ValueError, match='exactly one .gguf'):
        resolve_gguf_path(gguf_dir)
    gguf = gguf_dir / 'tiny.gguf'
    gguf.write_bytes(b'GGUF')
    assert resolve_gguf_path(gguf_dir) == gguf
    assert resolve_gguf_path(gguf) == gguf
    assert parse_num_ctx({'parameters': 'temperature 0.2\nnum_ctx                        512\n'}) == 512
    assert parse_num_ctx({'parameters': ''}) is None


def test_ollama_launcher_and_bound_probe_end_to_end_with_reviewed_bounds(tmp_path):
    fake_bin = tmp_path / 'fake_ollama'
    fake_bin.write_text(FAKE_OLLAMA_BIN, encoding='utf-8')
    fake_bin.chmod(0o755)

    weights = tmp_path / 'weights'
    weights.mkdir()
    (weights / 'tiny.gguf').write_bytes(b'GGUF-fake')

    port = _free_port()
    context = 64
    model_name = 'served-ollama'
    repo_root = Path(__file__).parents[1]
    env = dict(os.environ)
    env['PYTHONPATH'] = os.pathsep.join([
        str(repo_root / 'src'),
        str(repo_root / 'plugins/multivac-rsi-serving-builtin/src'),
    ])

    proc = subprocess.Popen(
        [
            sys.executable, '-m', 'multivac_rsi_serving_builtin.ollama_launcher',
            '--ollama-bin', str(fake_bin),
            '--weights', str(weights),
            '--served-model-name', model_name,
            '--host', '127.0.0.1',
            '--port', str(port),
            '--context-length', str(context),
            '--num-thread', '2',
            '--num-gpu', '0',
        ],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    base = f'http://127.0.0.1:{port}'
    try:
        deadline = time.monotonic() + 20.0
        while True:
            assert proc.poll() is None, proc.stderr.read()
            try:
                health = json.load(opener.open(base + '/health', timeout=2))
                if health.get('status') == 'ok':
                    break
            except Exception:
                assert time.monotonic() < deadline
                time.sleep(0.2)

        models = json.load(opener.open(base + '/v1/models', timeout=5))
        assert models['data'][0]['id'] == model_name
        assert models['data'][0]['max_model_len'] == context

        pid_file = tmp_path / 'serve.pid'
        pid_file.write_text(str(proc.pid), encoding='utf-8')
        probe_out = tmp_path / 'probe_out'
        run_bound_probe(base, model_name, context, 8, str(pid_file), str(probe_out))

        impl = json.loads((probe_out / 'implementation.json').read_text(encoding='utf-8'))
        neg = json.loads((probe_out / 'negative_test.json').read_text(encoding='utf-8'))
        assert impl['version'] == '0.40.13'
        assert impl['model_info']['max_model_len'] == context
        assert neg['http_status'] == 400
        assert neg['prompt_tokens'] > context
        assert neg['reported_context'] == context

        # Verify ReviewedContextBound accepts the produced receipt and bounds requests.
        driver = AgentDriverSpec(kind='local_serve', base_url=base + '/v1', model=model_name)
        receipt_path = tmp_path / 'reviewed_receipt.json'
        manifest = {
            'schema_version': ManagedOllamaService.receipt_schema_version,
            'base_url': driver.base_url,
            'model': driver.model,
            'max_model_len': context,
            'single_sequence_prompt_limit_verified': True,
            'completion_limit_verified': True,
            'reasoning_text_replay_verified': True,
            'reasoning_alias_text_replay_verified': True,
            'input_modalities': ['text'],
            'implementation': {
                'path': str((probe_out / 'implementation.json').resolve()),
                'sha256': hashlib.sha256((probe_out / 'implementation.json').read_bytes()).hexdigest(),
            },
            'negative_test': {
                'path': str((probe_out / 'negative_test.json').resolve()),
                'sha256': hashlib.sha256((probe_out / 'negative_test.json').read_bytes()).hexdigest(),
            },
        }
        receipt_path.write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
        bound = ReviewedContextBound(
            driver, receipt_path, hashlib.sha256(receipt_path.read_bytes()).hexdigest()
        )
        assert bound.context == context
        req_payload = json.dumps({
            'model': model_name,
            'messages': [{'role': 'user', 'content': 'Reply OK.'}],
            'max_tokens': 1,
        }).encode('utf-8')
        assert bound.bound_request('/chat/completions', req_payload) == context + 1
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
