"""In-pod launcher for ManagedOllamaService.

Starts the real ``ollama serve`` binary on a private loopback port, registers
the staged GGUF model completely offline via ``ollama create`` with explicit
``PARAMETER num_ctx`` and ``PARAMETER num_thread``, verifies the live model
via ``/api/show``, and exposes an OpenAI-compatible HTTP surface on
``--host:--port`` with:

* ``GET /health`` -> checks live Ollama ``/api/version``
* ``GET /v1/models`` -> reads live ``/api/tags`` + ``/api/show`` and surfaces
  the configured ``max_model_len`` (parsed from ``num_ctx``)
* ``POST /v1/chat/completions`` (and ``/v1/*``, ``/api/*``) -> transparently
  forwarded to the local Ollama server, preserving status codes (including
  Ollama's native HTTP 400 over-context refusal) and streaming responses.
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


_NUM_CTX_RE = re.compile(r'^\s*num_ctx\s+(\d+)\s*$', re.MULTILINE)


def resolve_gguf_path(weights: str | Path) -> Path:
    path = Path(weights)
    if path.is_file():
        if path.suffix.lower() != '.gguf':
            raise ValueError('Ollama weights file must have a .gguf suffix: ' + str(path))
        return path
    if path.is_dir():
        found = sorted(p for p in path.rglob('*.gguf') if p.is_file() and not p.is_symlink())
        if len(found) != 1:
            raise ValueError('Ollama weights directory must contain exactly one .gguf file: ' + str(path))
        return found[0]
    raise ValueError('Ollama weights path does not exist: ' + str(path))


def parse_num_ctx(show_payload: dict) -> int | None:
    params = show_payload.get('parameters')
    if not isinstance(params, str):
        return None
    match = _NUM_CTX_RE.search(params)
    return int(match.group(1)) if match else None


def _pick_loopback_port(avoid: int) -> int:
    for _ in range(16):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(('127.0.0.1', 0))
            port = sock.getsockname()[1]
            if port != avoid:
                return port
    raise RuntimeError('unable to allocate internal loopback port for ollama serve')


def _http_json(opener, url: str, payload: dict | None = None, timeout: float = 30.0) -> dict:
    if payload is None:
        req = urllib.request.Request(url, method='GET')
    else:
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode('utf-8'),
            headers={'Content-Type': 'application/json'},
            method='POST',
        )
    with opener.open(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode('utf-8'))


def _wait_ollama_ready(opener, internal_base: str, proc: subprocess.Popen, timeout_s: float = 120.0) -> str:
    deadline = time.monotonic() + timeout_s
    last_error = None
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f'ollama serve exited early with code {proc.returncode}')
        try:
            data = _http_json(opener, internal_base + '/api/version', timeout=3.0)
            version = str(data.get('version') or '').strip()
            if version:
                return version
        except Exception as exc:
            last_error = exc
        time.sleep(0.5)
    raise TimeoutError(f'ollama serve did not answer /api/version within {timeout_s}s: {last_error}')


def _model_matches(listed_name: str, served_name: str) -> bool:
    return listed_name == served_name or listed_name == served_name + ':latest'


def _build_handler(internal_host: str, internal_port: int, served_model_name: str):
    internal_base = f'http://{internal_host}:{internal_port}'
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    class OllamaProxyHandler(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'

        def log_message(self, fmt, *args):
            sys.stderr.write('[ollama-launcher] ' + (fmt % args) + '\n')
            sys.stderr.flush()

        def _send_json(self, status: int, body: dict):
            raw = json.dumps(body, ensure_ascii=False).encode('utf-8')
            self.send_response(status)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _handle_health(self):
            try:
                ver = _http_json(opener, internal_base + '/api/version', timeout=5.0)
                self._send_json(200, {'status': 'ok', 'ollama_version': ver.get('version')})
            except Exception as exc:
                self._send_json(503, {'status': 'unhealthy', 'error': str(exc)})

        def _handle_v1_models(self):
            try:
                tags = _http_json(opener, internal_base + '/api/tags', timeout=10.0)
                ver = _http_json(opener, internal_base + '/api/version', timeout=5.0)
                rows = []
                for entry in tags.get('models') or []:
                    name = entry.get('name') or entry.get('model') or ''
                    if not _model_matches(name, served_model_name):
                        continue
                    show = _http_json(opener, internal_base + '/api/show', {'name': served_model_name}, timeout=10.0)
                    ctx = parse_num_ctx(show)
                    rows.append({
                        'id': served_model_name,
                        'object': 'model',
                        'created': int(time.time()),
                        'owned_by': 'ollama',
                        'max_model_len': ctx,
                        'ollama_model': name,
                        'ollama_version': ver.get('version'),
                        'details': show.get('details'),
                    })
                self._send_json(200, {'object': 'list', 'data': rows})
            except Exception as exc:
                self._send_json(502, {'error': {'message': str(exc), 'type': 'proxy_error'}})

        def _forward(self):
            length = int(self.headers.get('Content-Length') or 0)
            body = self.rfile.read(length) if length > 0 else None
            conn = http.client.HTTPConnection(internal_host, internal_port, timeout=600)
            try:
                fwd_headers = {}
                for key in ('Content-Type', 'Accept', 'Authorization'):
                    val = self.headers.get(key)
                    if val is not None:
                        fwd_headers[key] = val
                if body is not None:
                    fwd_headers['Content-Length'] = str(len(body))
                conn.request(self.command, self.path, body=body, headers=fwd_headers)
                resp = conn.getresponse()
                data = resp.read()
                self.send_response(resp.status, resp.reason)
                content_type = resp.getheader('Content-Type') or 'application/json'
                self.send_header('Content-Type', content_type)
                self.send_header('Content-Length', str(len(data)))
                self.end_headers()
                if data:
                    self.wfile.write(data)
            except Exception as exc:
                self._send_json(502, {'error': {'message': str(exc), 'type': 'proxy_error'}})
            finally:
                conn.close()

        def do_GET(self):
            path = self.path.split('?', 1)[0]
            if path == '/health':
                self._handle_health()
            elif path == '/v1/models':
                self._handle_v1_models()
            else:
                self._forward()

        def do_POST(self):
            self._forward()

        def do_DELETE(self):
            self._forward()

    return OllamaProxyHandler


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='Managed Ollama launcher')
    parser.add_argument('--ollama-bin', required=True)
    parser.add_argument('--weights', required=True)
    parser.add_argument('--served-model-name', required=True)
    parser.add_argument('--host', default='0.0.0.0')
    parser.add_argument('--port', type=int, required=True)
    parser.add_argument('--context-length', type=int, required=True)
    parser.add_argument('--num-thread', type=int, default=None)
    parser.add_argument('--num-parallel', type=int, default=1)
    parser.add_argument('--num-gpu', type=int, default=None)
    parser.add_argument('--keep-alive', default='30m')
    args = parser.parse_args(argv)

    gguf_path = resolve_gguf_path(args.weights)
    internal_port = _pick_loopback_port(avoid=args.port)
    internal_host = '127.0.0.1'
    internal_base = f'http://{internal_host}:{internal_port}'

    work_dir = Path(tempfile.mkdtemp(prefix=f'ollama-managed-{args.port}-'))
    models_dir = work_dir / 'models'
    models_dir.mkdir(parents=True, exist_ok=True)
    serve_log = (work_dir / 'ollama-serve.log').open('wb')

    env = dict(os.environ)
    ollama_lib = str(Path(args.ollama_bin).resolve().parent.parent / 'lib' / 'ollama')
    if Path(ollama_lib).is_dir():
        existing_ld = env.get('LD_LIBRARY_PATH', '')
        env['LD_LIBRARY_PATH'] = ollama_lib + (':' + existing_ld if existing_ld else '')
    env['OLLAMA_HOST'] = f'{internal_host}:{internal_port}'
    env['OLLAMA_MODELS'] = str(models_dir)
    env['OLLAMA_CONTEXT_LENGTH'] = str(args.context_length)
    env['OLLAMA_NUM_PARALLEL'] = str(args.num_parallel)
    env['OLLAMA_MAX_LOADED_MODELS'] = '1'
    env['OLLAMA_KEEP_ALIVE'] = str(args.keep_alive)
    if args.num_gpu == 0:
        env['CUDA_VISIBLE_DEVICES'] = ''

    proc = subprocess.Popen(
        [args.ollama_bin, 'serve'],
        env=env,
        stdout=serve_log,
        stderr=subprocess.STDOUT,
    )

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
        serve_log.close()

    signal.signal(signal.SIGTERM, _shutdown)
    signal.signal(signal.SIGINT, _shutdown)

    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        version = _wait_ollama_ready(opener, internal_base, proc)
        lines = [
            f'FROM {gguf_path}',
            f'PARAMETER num_ctx {args.context_length}',
        ]
        if args.num_thread is not None and args.num_thread > 0:
            lines.append(f'PARAMETER num_thread {args.num_thread}')
        if args.num_gpu is not None:
            lines.append(f'PARAMETER num_gpu {args.num_gpu}')
        modelfile = work_dir / 'Modelfile'
        modelfile.write_text('\n'.join(lines) + '\n', encoding='utf-8')

        created = subprocess.run(
            [args.ollama_bin, 'create', args.served_model_name, '-f', str(modelfile)],
            env=env,
            capture_output=True,
            text=True,
            timeout=600,
        )
        if created.returncode != 0:
            raise RuntimeError(
                f'ollama create failed ({created.returncode}): {created.stderr.strip() or created.stdout.strip()}'
            )

        show = _http_json(opener, internal_base + '/api/show', {'name': args.served_model_name}, timeout=30.0)
        confirmed_ctx = parse_num_ctx(show)
        if confirmed_ctx != args.context_length:
            raise RuntimeError(
                f'ollama /api/show num_ctx {confirmed_ctx!r} does not match configured {args.context_length}'
            )

        handler_cls = _build_handler(internal_host, internal_port, args.served_model_name)
        ThreadingHTTPServer.allow_reuse_address = True
        httpd = ThreadingHTTPServer((args.host, args.port), handler_cls)
        sys.stderr.write(
            f'[ollama-launcher] ready version={version} model={args.served_model_name} '
            f'context={confirmed_ctx} listen={args.host}:{args.port} internal={internal_base}\n'
        )
        sys.stderr.flush()
        httpd.serve_forever()
    finally:
        _shutdown()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
