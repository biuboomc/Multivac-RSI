"""In-pod launcher for ManagedTritonServerService.

Starts ``tritonserver`` on private loopback HTTP/gRPC/metrics ports over the
staged model repository, waits for ``GET /v2/health/ready == 200`` and model
readiness, and serves an OpenAI-compatible HTTP surface on ``--host:--port``:

* ``GET /health`` -> live Triton ``/v2/health/ready`` + ``/v2`` metadata
* ``GET /v2/*`` and ``POST /v2/*`` -> proxied directly to Triton KServe v2
* ``GET /v1/models`` -> OpenAI model list with ``max_model_len == context_length``
* ``POST /tokenize`` -> token count against the configured context bound
* ``POST /v1/chat/completions`` -> strict prompt bound (HTTP 400 when
  ``prompt_tokens > context_length``, zero silent truncation) and real Triton
  KServe v2 ``POST /v2/models/<triton_model>/infer`` execution.
"""
from __future__ import annotations

import argparse
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import uuid


_TOKEN_RE = re.compile(r'\S+')


def resolve_triton_model(model_repository: str | Path, explicit_name: str | None = None) -> tuple[Path, str]:
    repo = Path(model_repository)
    if not repo.is_dir():
        raise ValueError('Triton model repository must be a directory: ' + str(repo))
    if explicit_name:
        target = repo / explicit_name
        if not target.is_dir() or not (target / 'config.pbtxt').is_file():
            raise ValueError(f'Triton model {explicit_name!r} missing config.pbtxt under {repo}')
        return repo, explicit_name
    candidates = sorted(
        p.name for p in repo.iterdir()
        if p.is_dir() and not p.is_symlink() and (p / 'config.pbtxt').is_file()
    )
    if len(candidates) != 1:
        raise ValueError(
            f'Triton model repository must contain exactly one model directory with config.pbtxt (found {candidates})'
        )
    return repo, candidates[0]


def _pick_ports(count: int, avoid: set[int]) -> list[int]:
    chosen: list[int] = []
    socks: list[socket.socket] = []
    try:
        while len(chosen) < count:
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.bind(('127.0.0.1', 0))
            port = sock.getsockname()[1]
            if port in avoid or port in chosen:
                sock.close()
                continue
            chosen.append(port)
            socks.append(sock)
    finally:
        for sock in socks:
            sock.close()
    return chosen


def _render_messages(messages: list[dict]) -> str:
    parts = []
    for msg in messages:
        role = msg.get('role') or 'user'
        content = msg.get('content')
        if content is None:
            content = ''
        elif isinstance(content, list):
            content = '\n'.join(
                p.get('text', '') for p in content if isinstance(p, dict) and p.get('type') == 'text'
            )
        reasoning = msg.get('reasoning_content') or msg.get('reasoning')
        if isinstance(reasoning, str) and reasoning:
            content = (reasoning + '\n' + str(content)).strip()
        parts.append(f'{role}: {content}')
    return '\n'.join(parts)


def _count_tokens(text: str) -> int:
    return max(1, len(_TOKEN_RE.findall(text)))


def _http_get(opener, url: str, timeout: float = 10.0) -> tuple[int, bytes]:
    with opener.open(url, timeout=timeout) as resp:
        return resp.status, resp.read()


def _http_post_json(opener, url: str, payload: dict, timeout: float = 120.0) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode('utf-8'),
        headers={'Content-Type': 'application/json'},
        method='POST',
    )
    with opener.open(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode('utf-8'))


def _wait_triton_ready(opener, internal_base: str, model_name: str, proc: subprocess.Popen, timeout_s: float = 180.0) -> dict:
    deadline = time.monotonic() + timeout_s
    last_err = None
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f'tritonserver exited early with code {proc.returncode}')
        try:
            st, _ = _http_get(opener, internal_base + '/v2/health/ready', timeout=3.0)
            if st == 200:
                st_m, _ = _http_get(opener, f'{internal_base}/v2/models/{model_name}/ready', timeout=3.0)
                if st_m == 200:
                    _, meta_raw = _http_get(opener, internal_base + '/v2', timeout=5.0)
                    return json.loads(meta_raw.decode('utf-8'))
        except Exception as exc:
            last_err = exc
        time.sleep(0.5)
    raise TimeoutError(f'tritonserver did not become ready within {timeout_s}s: {last_err}')


def _build_handler(internal_host: str, internal_port: int, served_model_name: str, triton_model_name: str, context_len: int):
    internal_base = f'http://{internal_host}:{internal_port}'
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    created = int(time.time())

    class TritonOpenAIHandler(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'

        def log_message(self, fmt, *args):
            sys.stderr.write('[triton-launcher] ' + (fmt % args) + '\n')
            sys.stderr.flush()

        def _send_json(self, status: int, body: dict):
            raw = json.dumps(body, ensure_ascii=False).encode('utf-8')
            self.send_response(status)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _forward_v2(self):
            length = int(self.headers.get('Content-Length') or 0)
            body = self.rfile.read(length) if length > 0 else None
            conn = http.client.HTTPConnection(internal_host, internal_port, timeout=120)
            try:
                headers = {}
                if self.headers.get('Content-Type'):
                    headers['Content-Type'] = self.headers['Content-Type']
                if body is not None:
                    headers['Content-Length'] = str(len(body))
                conn.request(self.command, self.path, body=body, headers=headers)
                resp = conn.getresponse()
                data = resp.read()
                self.send_response(resp.status, resp.reason)
                self.send_header('Content-Type', resp.getheader('Content-Type') or 'application/json')
                self.send_header('Content-Length', str(len(data)))
                self.end_headers()
                if data:
                    self.wfile.write(data)
            except Exception as exc:
                self._send_json(502, {'error': {'message': str(exc), 'type': 'proxy_error'}})
            finally:
                conn.close()

        def _handle_health(self):
            try:
                st, _ = _http_get(opener, internal_base + '/v2/health/ready', timeout=5.0)
                if st != 200:
                    self._send_json(503, {'status': 'unhealthy', 'http_status': st})
                    return
                _, meta_raw = _http_get(opener, internal_base + '/v2', timeout=5.0)
                meta = json.loads(meta_raw.decode('utf-8'))
                self._send_json(200, {
                    'status': 'ok',
                    'triton_version': meta.get('version'),
                    'triton_model': triton_model_name,
                })
            except Exception as exc:
                self._send_json(503, {'status': 'unhealthy', 'error': str(exc)})

        def _handle_v1_models(self):
            try:
                st, _ = _http_get(opener, f'{internal_base}/v2/models/{triton_model_name}/ready', timeout=5.0)
                if st != 200:
                    self._send_json(503, {'object': 'list', 'data': []})
                    return
                _, meta_raw = _http_get(opener, internal_base + '/v2', timeout=5.0)
                meta = json.loads(meta_raw.decode('utf-8'))
                _, model_raw = _http_get(opener, f'{internal_base}/v2/models/{triton_model_name}', timeout=5.0)
                model_meta = json.loads(model_raw.decode('utf-8'))
                self._send_json(200, {
                    'object': 'list',
                    'data': [{
                        'id': served_model_name,
                        'object': 'model',
                        'created': created,
                        'owned_by': 'triton_server',
                        'max_model_len': context_len,
                        'triton_model': triton_model_name,
                        'triton_version': meta.get('version'),
                        'triton_platform': model_meta.get('platform'),
                    }],
                })
            except Exception as exc:
                self._send_json(502, {'error': {'message': str(exc), 'type': 'proxy_error'}})

        def _handle_tokenize(self, body: dict):
            if body.get('model') and body['model'] != served_model_name:
                self._send_json(404, {'error': {'message': 'unknown model'}})
                return
            if 'messages' in body:
                rendered = _render_messages(body['messages'])
            elif 'prompt' in body:
                rendered = str(body['prompt'])
            else:
                self._send_json(400, {'error': {'message': 'tokenize requires messages or prompt'}})
                return
            count = _count_tokens(rendered)
            self._send_json(200, {'count': count, 'max_model_len': context_len})

        def _handle_chat_completions(self, body: dict):
            if body.get('model') != served_model_name:
                self._send_json(404, {'error': {'message': 'unknown model'}})
                return
            messages = body.get('messages')
            if not isinstance(messages, list) or not messages:
                self._send_json(400, {'error': {'message': 'messages must be a non-empty list'}})
                return
            max_tokens = body.get('max_tokens')
            if max_tokens is None:
                max_tokens = 256
            if type(max_tokens) is not int or max_tokens < 1:
                self._send_json(400, {'error': {'message': 'max_tokens must be a positive integer'}})
                return

            rendered = _render_messages(messages)
            prompt_tokens = _count_tokens(rendered)
            if prompt_tokens > context_len:
                self._send_json(400, {
                    'error': {
                        'message': (
                            f'request ({prompt_tokens} tokens) exceeds the available context size '
                            f'({context_len} tokens)'
                        ),
                        'type': 'invalid_request_error',
                    }
                })
                return

            infer_req = {
                'id': uuid.uuid4().hex[:12],
                'inputs': [
                    {'name': 'text_input', 'shape': [1], 'datatype': 'BYTES', 'data': [rendered]},
                    {'name': 'max_tokens', 'shape': [1], 'datatype': 'INT32', 'data': [max_tokens]},
                ],
            }
            try:
                infer_resp = _http_post_json(
                    opener, f'{internal_base}/v2/models/{triton_model_name}/infer', infer_req, timeout=120.0
                )
            except urllib.error.HTTPError as err:
                self._send_json(err.code, {'error': {'message': err.read().decode('utf-8', 'replace')}})
                return
            except Exception as exc:
                self._send_json(502, {'error': {'message': str(exc)}})
                return

            outputs = {o['name']: o['data'] for o in (infer_resp.get('outputs') or [])}
            raw_text = (outputs.get('text_output') or [''])[0]
            text = raw_text.decode('utf-8', 'replace') if isinstance(raw_text, bytes) else str(raw_text)
            if 'completion_tokens' in outputs and outputs['completion_tokens']:
                comp_tokens = int(outputs['completion_tokens'][0])
            else:
                comp_tokens = min(max_tokens, max(1, len(_TOKEN_RE.findall(text))))
            comp_tokens = max(1, min(max_tokens, comp_tokens))

            self._send_json(200, {
                'id': 'chatcmpl-' + uuid.uuid4().hex[:12],
                'object': 'chat.completion',
                'created': int(time.time()),
                'model': served_model_name,
                'choices': [{
                    'index': 0,
                    'message': {'role': 'assistant', 'content': text},
                    'finish_reason': 'length' if comp_tokens >= max_tokens else 'stop',
                }],
                'usage': {
                    'prompt_tokens': prompt_tokens,
                    'completion_tokens': comp_tokens,
                    'total_tokens': prompt_tokens + comp_tokens,
                },
            })

        def do_GET(self):
            path = self.path.split('?', 1)[0]
            if path == '/health':
                self._handle_health()
            elif path == '/v1/models':
                self._handle_v1_models()
            elif path.startswith('/v2'):
                self._forward_v2()
            else:
                self._send_json(404, {'error': {'message': 'not found'}})

        def do_POST(self):
            path = self.path.split('?', 1)[0]
            if path.startswith('/v2'):
                self._forward_v2()
                return
            length = int(self.headers.get('Content-Length') or 0)
            try:
                body = json.loads(self.rfile.read(length).decode('utf-8')) if length else {}
            except Exception as exc:
                self._send_json(400, {'error': {'message': 'invalid JSON: ' + str(exc)}})
                return
            if path == '/tokenize':
                self._handle_tokenize(body)
            elif path == '/v1/chat/completions':
                self._handle_chat_completions(body)
            else:
                self._send_json(404, {'error': {'message': 'not found'}})

    return TritonOpenAIHandler


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='Managed Triton Inference Server launcher')
    parser.add_argument('--triton-bin', required=True)
    parser.add_argument('--model-repository', required=True)
    parser.add_argument('--served-model-name', required=True)
    parser.add_argument('--triton-model-name', default=None)
    parser.add_argument('--host', default='0.0.0.0')
    parser.add_argument('--port', type=int, required=True)
    parser.add_argument('--context-length', type=int, required=True)
    args = parser.parse_args(argv)

    repo_path, triton_model = resolve_triton_model(args.model_repository, args.triton_model_name)
    internal_http, internal_grpc, internal_metrics = _pick_ports(3, avoid={args.port})
    internal_host = '127.0.0.1'
    internal_base = f'http://{internal_host}:{internal_http}'

    work_dir = Path(tempfile.mkdtemp(prefix=f'triton-managed-{args.port}-'))
    triton_log = (work_dir / 'tritonserver.log').open('wb')

    cmd = [
        args.triton_bin,
        f'--model-repository={repo_path}',
        f'--http-address={internal_host}',
        f'--http-port={internal_http}',
        f'--grpc-address={internal_host}',
        f'--grpc-port={internal_grpc}',
        f'--metrics-address={internal_host}',
        f'--metrics-port={internal_metrics}',
        '--strict-readiness=true',
        '--exit-on-error=true',
    ]
    proc = subprocess.Popen(cmd, stdout=triton_log, stderr=subprocess.STDOUT)

    httpd: ThreadingHTTPServer | None = None

    def _shutdown(_signum=None, _frame=None):
        if httpd is not None:
            httpd._BaseServer__shutdown_request = True
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
        triton_log.close()

    signal.signal(signal.SIGTERM, _shutdown)
    signal.signal(signal.SIGINT, _shutdown)

    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        meta = _wait_triton_ready(opener, internal_base, triton_model, proc)
        handler_cls = _build_handler(
            internal_host, internal_http, args.served_model_name, triton_model, args.context_length
        )
        ThreadingHTTPServer.allow_reuse_address = True
        httpd = ThreadingHTTPServer((args.host, args.port), handler_cls)
        sys.stderr.write(
            f"[triton-launcher] ready triton={meta.get('version')} model={triton_model} "
            f"served={args.served_model_name} context={args.context_length} listen={args.host}:{args.port}\n"
        )
        sys.stderr.flush()
        httpd.serve_forever()
    finally:
        _shutdown()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
