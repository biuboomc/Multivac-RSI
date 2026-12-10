"""Unit and contract tests for ManagedTritonServerService, triton_server_launcher, and triton_server_bound_probe."""
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import urllib.request

import pytest

from multivac_rsi.agent_driver import AgentDriverSpec
from multivac_rsi.driver_services.reviewed_bounds import ReviewedContextBound
from multivac_rsi.plugin_reference import resolve
from multivac_rsi_serving_builtin.triton_server import ManagedTritonServerService
from multivac_rsi_serving_builtin.triton_server_bound_probe import probe as run_bound_probe
from multivac_rsi_serving_builtin.triton_server_launcher import resolve_triton_model

IMAGE = 'registry.example/project/triton@sha256:' + '5' * 64


FAKE_TRITON_BIN = '''#!/usr/bin/env python3
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import sys

http_host = '127.0.0.1'
http_port = 8001
repo = None
for arg in sys.argv[1:]:
    if arg.startswith('--http-address='):
        http_host = arg.split('=', 1)[1]
    elif arg.startswith('--http-port='):
        http_port = int(arg.split('=', 1)[1])
    elif arg.startswith('--model-repository='):
        repo = Path(arg.split('=', 1)[1])

models = sorted(p.name for p in repo.iterdir() if p.is_dir() and (p / 'config.pbtxt').is_file())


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
        if self.path == '/v2/health/ready':
            self.send_response(200); self.send_header('Content-Length', '0'); self.end_headers()
        elif self.path == '/v2':
            self._json(200, {'name': 'triton', 'version': '2.61.0', 'extensions': ['classification', 'sequence']})
        elif self.path.startswith('/v2/models/') and self.path.endswith('/ready'):
            m = self.path.split('/')[3]
            if m in models:
                self.send_response(200); self.send_header('Content-Length', '0'); self.end_headers()
            else:
                self.send_response(404); self.end_headers()
        elif self.path.startswith('/v2/models/'):
            m = self.path.split('/')[3]
            if m in models:
                self._json(200, {'name': m, 'versions': ['1'], 'platform': 'python'})
            else:
                self._json(404, {'error': 'not found'})
        else:
            self._json(404, {'error': 'not found'})

    def do_POST(self):
        length = int(self.headers.get('Content-Length') or 0)
        body = json.loads(self.rfile.read(length).decode('utf-8')) if length else {}
        if self.path.startswith('/v2/models/') and self.path.endswith('/infer'):
            m = self.path.split('/')[3]
            inputs = {i['name']: i['data'] for i in body.get('inputs', [])}
            prompt = str((inputs.get('text_input') or [''])[0])
            max_t = int((inputs.get('max_tokens') or [1])[0])
            reply = 'OK' if max_t == 1 else ('12' if '7 + 5' in prompt else 'Yellow')
            self._json(200, {
                'model_name': m,
                'outputs': [
                    {'name': 'text_output', 'shape': [1], 'datatype': 'BYTES', 'data': [reply]},
                    {'name': 'completion_tokens', 'shape': [1], 'datatype': 'INT32', 'data': [1]},
                ],
            })
        else:
            self._json(404, {'error': 'not found'})


ThreadingHTTPServer.allow_reuse_address = True
ThreadingHTTPServer((http_host, http_port), Handler).serve_forever()
'''


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(('127.0.0.1', 0))
        return s.getsockname()[1]


def test_entry_point_resolves_managed_triton_server():
    entries = resolve('multivac_rsi.driver_services', ['managed-triton-server'])
    assert len(entries) == 1
    assert entries[0].load() is ManagedTritonServerService


def test_managed_triton_argv_validation_and_endpoint_serves(tmp_path):
    svc = ManagedTritonServerService(
        image=IMAGE, model_source=tmp_path, runtime_source_root=tmp_path,
        context=1024, output_allowance=128, ttl_s=300, gpu=0, cpu=4, mem_gb=16,
        port=8000, triton_model_name='echo_lm',
    )
    assert svc.runtime_packages() == ('multivac_rsi_serving_builtin',)
    driver = AgentDriverSpec(kind='local_serve', base_url='http://pending/v1', model='served-triton')
    argv = svc.server_argv(
        driver=driver, weights='/job/model', adapter=None,
        environment={'PYTHONPATH': '/job/runtime'}, runtime={'PYTHONPATH': '/job/runtime'},
    )
    assert argv[:3] == ['env', 'PYTHONPATH=/job/runtime', '/usr/bin/python3']
    assert 'multivac_rsi_serving_builtin.triton_server_launcher' in argv
    assert argv[argv.index('--context-length') + 1] == '1024'
    assert argv[argv.index('--triton-model-name') + 1] == 'echo_lm'
    assert svc.endpoint_serves({'data': [{'id': 'served-triton', 'max_model_len': 1024}]}, driver)
    assert not svc.endpoint_serves({'data': [{'id': 'served-triton', 'max_model_len': 512}]}, driver)

    for bad in (['--context-length', '9999'], ['--model-repository', '/x'], ['--served-model-name', 'x']):
        with pytest.raises(ValueError, match='cannot override'):
            ManagedTritonServerService(
                image=IMAGE, model_source=tmp_path, runtime_source_root=tmp_path,
                context=1024, output_allowance=128, ttl_s=300, server_args=bad,
            )


def test_resolve_triton_model(tmp_path):
    with pytest.raises(ValueError, match='exactly one model directory'):
        resolve_triton_model(tmp_path)
    m = tmp_path / 'tiny_py'
    m.mkdir()
    (m / 'config.pbtxt').write_text('name: "tiny_py"\nbackend: "python"\n', encoding='utf-8')
    assert resolve_triton_model(tmp_path) == (tmp_path, 'tiny_py')


def test_triton_launcher_and_bound_probe_end_to_end_with_reviewed_bounds(tmp_path):
    fake_bin = tmp_path / 'fake_tritonserver'
    fake_bin.write_text(FAKE_TRITON_BIN, encoding='utf-8')
    fake_bin.chmod(0o755)

    repo = tmp_path / 'model_repo'
    (repo / 'tiny_py' / '1').mkdir(parents=True)
    (repo / 'tiny_py' / 'config.pbtxt').write_text('name: "tiny_py"\nbackend: "python"\n', encoding='utf-8')

    port = _free_port()
    context = 64
    model_name = 'served-triton'
    repo_root = Path(__file__).parents[1]
    env = dict(os.environ)
    env['PYTHONPATH'] = os.pathsep.join([
        str(repo_root / 'src'),
        str(repo_root / 'plugins/multivac-rsi-serving-builtin/src'),
    ])

    proc = subprocess.Popen(
        [
            sys.executable, '-m', 'multivac_rsi_serving_builtin.triton_server_launcher',
            '--triton-bin', str(fake_bin),
            '--model-repository', str(repo),
            '--served-model-name', model_name,
            '--host', '127.0.0.1',
            '--port', str(port),
            '--context-length', str(context),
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

        pid_file = tmp_path / 'serve.pid'
        pid_file.write_text(str(proc.pid), encoding='utf-8')
        probe_out = tmp_path / 'probe_out'
        run_bound_probe(base, model_name, context, 8, str(pid_file), str(probe_out))

        impl = json.loads((probe_out / 'implementation.json').read_text(encoding='utf-8'))
        neg = json.loads((probe_out / 'negative_test.json').read_text(encoding='utf-8'))
        assert impl['version'] == '2.61.0'
        assert neg['http_status'] == 400 and neg['prompt_tokens'] > context

        req = urllib.request.Request(
            base + '/v1/chat/completions',
            data=json.dumps({
                'model': model_name,
                'messages': [{'role': 'user', 'content': 'what is 7 + 5?'}],
                'max_tokens': 8,
            }).encode('utf-8'),
            headers={'Content-Type': 'application/json'},
        )
        chat = json.loads(opener.open(req, timeout=10).read().decode('utf-8'))
        assert chat['choices'][0]['message']['content'] == '12'
        assert chat['usage']['completion_tokens'] == 1

        driver = AgentDriverSpec(kind='local_serve', base_url=base + '/v1', model=model_name)
        receipt_path = tmp_path / 'reviewed_receipt.json'
        receipt_path.write_text(json.dumps({
            'schema_version': ManagedTritonServerService.receipt_schema_version,
            'base_url': driver.base_url, 'model': model_name, 'max_model_len': context,
            'single_sequence_prompt_limit_verified': True, 'completion_limit_verified': True,
            'implementation': {'path': str(probe_out / 'implementation.json'),
                               'sha256': hashlib.sha256((probe_out / 'implementation.json').read_bytes()).hexdigest()},
            'negative_test': {'path': str(probe_out / 'negative_test.json'),
                              'sha256': hashlib.sha256((probe_out / 'negative_test.json').read_bytes()).hexdigest()},
        }), encoding='utf-8')
        bound = ReviewedContextBound(driver, receipt_path, hashlib.sha256(receipt_path.read_bytes()).hexdigest())
        assert bound.context == context
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
