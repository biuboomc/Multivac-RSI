"""Fresh Ray Serve service evidence. Fixed infrastructure tests, not research iterations.

Runs inside the deployment on the contract's probe command line
``(base, model, context, output, pid_file, destination)`` and writes
``implementation.json`` and ``negative_test.json`` for the reviewed-context
bound receipt.
"""
import hashlib
import json
import os
from pathlib import Path
import sys
import urllib.error
import urllib.request


def _find_launcher_file(argv: list[str], pid: int) -> Path | None:
    roots: list[str] = []
    for item in argv:
        if item.startswith('PYTHONPATH='):
            roots.extend(item.split('=', 1)[1].split(os.pathsep))
    try:
        env_raw = Path('/proc', str(pid), 'environ').read_bytes().split(b'\0')
        for entry in env_raw:
            if entry.startswith(b'PYTHONPATH='):
                roots.extend(entry.decode('utf-8', 'replace').split('=', 1)[1].split(os.pathsep))
    except OSError:
        pass
    for root in roots:
        if not root:
            continue
        candidate = Path(root) / 'multivac_rsi_serving_builtin' / 'ray_serve_launcher.py'
        if candidate.is_file():
            return candidate
    try:
        import multivac_rsi_serving_builtin.ray_serve_launcher as launcher_mod
        return Path(launcher_mod.__file__)
    except Exception:
        return None


def probe(base, model, context, output, pid_file, destination):
    import ray

    dest = Path(destination)
    dest.mkdir(parents=True, exist_ok=True)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def get(path):
        return json.load(opener.open(base + path, timeout=15))

    def post(path, value):
        req = urllib.request.Request(
            base + path,
            data=json.dumps(value).encode('utf-8'),
            headers={'Content-Type': 'application/json'},
        )
        return json.load(opener.open(req, timeout=120))

    health = get('/health')
    if health.get('status') != 'ok':
        raise ValueError('ray serve /health is not ok')

    models = get('/v1/models')
    row = next(r for r in models['data'] if r['id'] == model)
    if row.get('max_model_len') != context:
        raise ValueError('service context differs')

    pid = int(Path(pid_file).read_text().strip())
    argv = [p.decode() for p in Path('/proc', str(pid), 'cmdline').read_bytes().split(b'\0') if p]
    if argv[argv.index('--context-length') + 1] != str(context):
        raise ValueError('process context differs')

    sources = []
    launcher_path = _find_launcher_file(argv, pid)
    if launcher_path is not None and launcher_path.is_file():
        text = launcher_path.read_text(encoding='utf-8')
        sources.append({
            'file': launcher_path.name,
            'sha256': hashlib.sha256(launcher_path.read_bytes()).hexdigest(),
            'relevant_lines': [s.strip() for s in text.splitlines() if 'context_len' in s or 'max_new_tokens' in s],
        })
    ray_file = getattr(ray, '__file__', None)
    if ray_file:
        serve_api = Path(ray_file).parent / 'serve' / 'api.py'
        if serve_api.is_file():
            sources.append({
                'file': 'ray/serve/api.py',
                'sha256': hashlib.sha256(serve_api.read_bytes()).hexdigest(),
            })
    if not sources:
        raise ValueError('no service implementation evidence')

    messages = [{'role': 'user', 'content': 'x ' * (context + 16)}]
    tokenized = post('/tokenize', {'model': model, 'messages': messages})
    count = tokenized['count']
    if count <= context:
        raise ValueError('negative prompt did not exceed context')
    if tokenized.get('max_model_len') != context:
        raise ValueError('tokenizer context differs')

    try:
        post('/v1/chat/completions', {'model': model, 'messages': messages, 'max_tokens': output})
    except urllib.error.HTTPError as error:
        if error.code != 400:
            raise
        rejected = json.loads(error.read().decode('utf-8', 'replace'))
    else:
        raise ValueError('over-context request was accepted')

    implementation = {
        'version': ray.__version__,
        'health': health,
        'model_info': row,
        'server_argv': argv,
        'source_files': sources,
    }
    negative = {
        'context': context,
        'prompt_tokens': count,
        'http_status': 400,
        'error': rejected,
        'requested_max_tokens': output,
    }
    for name, value in [('implementation', implementation), ('negative_test', negative)]:
        (dest / (name + '.json')).write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'ok': True}))


if __name__ == '__main__':
    probe(sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5], sys.argv[6])
