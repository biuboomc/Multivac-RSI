"""Fresh Triton Inference Server service evidence. Fixed infrastructure tests, not research iterations.

Runs inside the deployment on the contract's probe command line
``(base, model, context, output, pid_file, destination)`` and verifies:
- ``GET /health`` -> ``status == 'ok'``
- ``GET /v2`` and ``GET /v2/health/ready`` -> real Triton KServe v2 server metadata
- ``GET /v1/models`` -> ``max_model_len == context``
- ``/proc/<pid>/cmdline`` -> ``--context-length <context>``
- ``POST /tokenize`` -> count exceeds ``context``
- ``POST /v1/chat/completions`` -> HTTP 400 over-context refusal
"""
import hashlib
import json
from pathlib import Path
import sys
import urllib.error
import urllib.request


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1048576), b''):
            h.update(chunk)
    return h.hexdigest()


def probe(base, model, context, output, pid_file, destination):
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
        raise ValueError('triton service /health is not ok')

    triton_meta = get('/v2')
    triton_version = str(triton_meta.get('version') or '').strip()
    if not triton_version:
        raise ValueError('triton /v2 returned no version')

    with opener.open(base + '/v2/health/ready', timeout=15) as ready_resp:
        if ready_resp.status != 200:
            raise ValueError('triton /v2/health/ready did not return 200')

    models = get('/v1/models')
    row = next(r for r in models['data'] if r['id'] == model)
    if row.get('max_model_len') != context:
        raise ValueError('service context differs')

    pid = int(Path(pid_file).read_text().strip())
    argv = [p.decode() for p in Path('/proc', str(pid), 'cmdline').read_bytes().split(b'\0') if p]
    if argv[argv.index('--context-length') + 1] != str(context):
        raise ValueError('process context differs')

    sources = []
    if '--triton-bin' in argv:
        bin_path = Path(argv[argv.index('--triton-bin') + 1])
        if bin_path.is_file():
            sources.append({'file': str(bin_path), 'sha256': _sha256_file(bin_path), 'kind': 'triton_binary'})
    try:
        import multivac_rsi_serving_builtin.triton_server_launcher as launcher_mod
        launcher_path = Path(launcher_mod.__file__)
        text = launcher_path.read_text(encoding='utf-8')
        sources.append({
            'file': launcher_path.name,
            'sha256': _sha256_file(launcher_path),
            'relevant_lines': [s.strip() for s in text.splitlines() if 'context_len' in s or 'max_tokens' in s],
        })
    except Exception:
        pass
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
        'version': triton_version,
        'triton_v2': triton_meta,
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
