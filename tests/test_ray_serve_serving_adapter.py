"""Unit and contract tests for ManagedRayServeService, ray_serve_launcher, and ray_serve_bound_probe."""
import hashlib
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import socket
import sys
import threading
from types import SimpleNamespace

import pytest

from multivac_rsi.agent_driver import AgentDriverSpec
from multivac_rsi.driver_services.reviewed_bounds import ReviewedContextBound
from multivac_rsi.plugin_reference import resolve
from multivac_rsi_serving_builtin.ray_serve import ManagedRayServeService
from multivac_rsi_serving_builtin.ray_serve_bound_probe import probe as run_bound_probe
from multivac_rsi_serving_builtin.ray_serve_launcher import _render_messages

IMAGE = 'registry.example/project/ray_serve@sha256:' + '4' * 64


def test_entry_point_resolves_managed_ray_serve():
    entries = resolve('multivac_rsi.driver_services', ['managed-ray-serve'])
    assert len(entries) == 1
    assert entries[0].load() is ManagedRayServeService


def test_managed_ray_serve_argv_validation_and_endpoint_serves(tmp_path):
    svc = ManagedRayServeService(
        image=IMAGE, model_source=tmp_path, runtime_source_root=tmp_path,
        context=4096, output_allowance=512, ttl_s=300, gpu=1, cpu=4, mem_gb=32,
        port=8000, num_replicas=1, dtype='bfloat16',
    )
    assert svc.runtime_packages() == ('multivac_rsi_serving_builtin',)
    driver = AgentDriverSpec(kind='local_serve', base_url='http://pending/v1', model='qwen-ray')
    argv = svc.server_argv(
        driver=driver, weights='/job/model', adapter=None,
        environment={'PYTHONPATH': '/job/runtime'}, runtime={'PYTHONPATH': '/job/runtime'},
    )
    assert argv[:3] == ['env', 'PYTHONPATH=/job/runtime', '/usr/bin/python3']
    assert 'multivac_rsi_serving_builtin.ray_serve_launcher' in argv
    assert argv[argv.index('--context-length') + 1] == '4096'
    assert argv[argv.index('--served-model-name') + 1] == 'qwen-ray'
    assert argv[argv.index('--num-gpus') + 1] == '1'
    assert argv[argv.index('--dtype') + 1] == 'bfloat16'

    assert svc.endpoint_serves({'data': [{'id': 'qwen-ray', 'max_model_len': 4096}]}, driver)
    assert not svc.endpoint_serves({'data': [{'id': 'qwen-ray', 'max_model_len': 2048}]}, driver)
    assert not svc.endpoint_serves({'data': [{'id': 'other', 'max_model_len': 4096}]}, driver)

    for bad in (['--context-length', '9999'], ['--served-model-name', 'x'], ['--model-path', '/x']):
        with pytest.raises(ValueError, match='cannot override'):
            ManagedRayServeService(
                image=IMAGE, model_source=tmp_path, runtime_source_root=tmp_path,
                context=4096, output_allowance=512, ttl_s=300, server_args=bad,
            )
    with pytest.raises(ValueError, match='dtype'):
        ManagedRayServeService(
            image=IMAGE, model_source=tmp_path, runtime_source_root=tmp_path,
            context=4096, output_allowance=512, ttl_s=300, dtype='int4',
        )


def test_render_messages_handles_reasoning_replay_and_tool_calls():
    class StubTokenizer:
        chat_template = 'present'

        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **kwargs):
            return '|'.join(f"{m['role']}:{m['content']}" for m in messages)

    rendered = _render_messages(StubTokenizer(), [
        {'role': 'user', 'content': 'check'},
        {'role': 'assistant', 'content': None, 'reasoning_content': 'thinking',
         'tool_calls': [{'id': '1', 'type': 'function', 'function': {'name': 'status', 'arguments': '{}'}}]},
        {'role': 'tool', 'tool_call_id': '1', 'content': 'running'},
    ])
    assert 'user:check' in rendered and 'assistant:thinking' in rendered and 'tool:running' in rendered


def test_ray_serve_bound_probe_verifies_endpoints_and_400_refusal(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, 'ray', SimpleNamespace(__version__='2.59.0'))
    context = 64
    model_name = 'served-ray'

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
            if self.path == '/health':
                self._json(200, {'status': 'ok', 'ray_version': '2.59.0', 'device': 'cuda'})
            elif self.path == '/v1/models':
                self._json(200, {'object': 'list', 'data': [{'id': model_name, 'max_model_len': context}]})
            else:
                self._json(404, {'error': 'not found'})

        def do_POST(self):
            length = int(self.headers.get('Content-Length') or 0)
            body = json.loads(self.rfile.read(length).decode('utf-8')) if length else {}
            if self.path == '/tokenize':
                text = body['messages'][0]['content']
                count = len(text.split())
                self._json(200, {'tokens': list(range(count)), 'count': count, 'max_model_len': context})
            elif self.path == '/v1/chat/completions':
                count = len(body['messages'][0]['content'].split())
                if count > context:
                    self._json(400, {'error': {'message': f'prompt {count} exceeds {context}'}})
                else:
                    self._json(200, {'choices': [{'message': {'content': 'ok'}}],
                                     'usage': {'prompt_tokens': count, 'completion_tokens': 1}})
            else:
                self._json(404, {'error': 'not found'})

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(('127.0.0.1', 0))
        port = s.getsockname()[1]

    server = ThreadingHTTPServer(('127.0.0.1', port), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        pid_file = tmp_path / 'serve.pid'
        pid_file.write_text('999999', encoding='utf-8')
        orig_read_bytes = Path.read_bytes

        def fake_read_bytes(self):
            if str(self) == '/proc/999999/cmdline':
                return b'\0'.join([b'python3', b'-m', b'ray_serve_launcher', b'--context-length', str(context).encode()])
            return orig_read_bytes(self)

        monkeypatch.setattr(Path, 'read_bytes', fake_read_bytes)
        out_dir = tmp_path / 'probe_out'
        run_bound_probe(f'http://127.0.0.1:{port}', model_name, context, 16, str(pid_file), str(out_dir))
        impl = json.loads((out_dir / 'implementation.json').read_text(encoding='utf-8'))
        neg = json.loads((out_dir / 'negative_test.json').read_text(encoding='utf-8'))
        assert impl['version'] == '2.59.0'
        assert neg['http_status'] == 400 and neg['prompt_tokens'] > context

        driver = AgentDriverSpec(kind='local_serve', base_url=f'http://127.0.0.1:{port}/v1', model=model_name)
        receipt_path = tmp_path / 'receipt.json'
        receipt_path.write_text(json.dumps({
            'schema_version': ManagedRayServeService.receipt_schema_version,
            'base_url': driver.base_url, 'model': model_name, 'max_model_len': context,
            'single_sequence_prompt_limit_verified': True, 'completion_limit_verified': True,
            'implementation': {'path': str(out_dir / 'implementation.json'),
                               'sha256': hashlib.sha256((out_dir / 'implementation.json').read_bytes()).hexdigest()},
            'negative_test': {'path': str(out_dir / 'negative_test.json'),
                              'sha256': hashlib.sha256((out_dir / 'negative_test.json').read_bytes()).hexdigest()},
        }), encoding='utf-8')
        bound = ReviewedContextBound(driver, receipt_path, hashlib.sha256(receipt_path.read_bytes()).hexdigest())
        assert bound.context == context
    finally:
        server.shutdown()
        server.server_close()
