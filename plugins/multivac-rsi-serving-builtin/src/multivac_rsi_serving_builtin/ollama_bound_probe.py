"""Fresh Ollama service evidence. Fixed infrastructure tests, not research iterations.

Runs inside the deployment on the contract's probe command line
``(base, model, context, output, pid_file, destination)`` and writes the same
two artifacts the reviewed-context receipt freezes for any serving library:

* ``implementation.json``: Ollama server version, ``/v1/models`` card,
  ``/api/show`` manifest parameters (confirming ``num_ctx == context``),
  observed process command line from ``/proc/<pid>/cmdline``, and SHA-256
  digests of the Ollama binary and launcher source.
* ``negative_test.json``: real HTTP 400 rejection of an over-context prompt
  against ``POST /v1/chat/completions``, verifying Ollama's own measured prompt
  token count exceeds ``context`` and its reported context limit equals
  ``context``.
"""
import hashlib
import json
from pathlib import Path
import re
import sys
import urllib.error
import urllib.request


_NUM_CTX_RE = re.compile(r'^\s*num_ctx\s+(\d+)\s*$', re.MULTILINE)
_OVER_CTX_RE = re.compile(
    r'request\s*\((\d+)\s*tokens\)\s*exceeds\s+the\s+available\s+context\s+size\s*\((\d+)\s*tokens\)'
)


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
        raise ValueError('ollama service /health is not ok')

    version_info = get('/api/version')
    server_version = str(version_info.get('version') or '').strip()
    if not server_version:
        raise ValueError('ollama /api/version returned no version')

    models = get('/v1/models')
    row = next(r for r in models['data'] if r['id'] == model)
    if row.get('max_model_len') != context:
        raise ValueError('service context differs')

    show = post('/api/show', {'name': model})
    params = show.get('parameters') or ''
    ctx_match = _NUM_CTX_RE.search(params)
    if not ctx_match or int(ctx_match.group(1)) != context:
        raise ValueError('ollama /api/show num_ctx differs from configured context')

    pid = int(Path(pid_file).read_text().strip())
    argv = [p.decode() for p in Path('/proc', str(pid), 'cmdline').read_bytes().split(b'\0') if p]
    if argv[argv.index('--context-length') + 1] != str(context):
        raise ValueError('process context differs')
    if argv[argv.index('--served-model-name') + 1] != model:
        raise ValueError('process served model name differs')

    sources = []
    if '--ollama-bin' in argv:
        bin_path = Path(argv[argv.index('--ollama-bin') + 1])
        if bin_path.is_file():
            sources.append({
                'file': str(bin_path),
                'sha256': _sha256_file(bin_path),
                'kind': 'ollama_binary',
            })
    try:
        import multivac_rsi_serving_builtin.ollama_launcher as launcher_mod
        launcher_path = Path(launcher_mod.__file__)
        text = launcher_path.read_text(encoding='utf-8')
        sources.append({
            'file': launcher_path.name,
            'sha256': _sha256_file(launcher_path),
            'relevant_lines': [s.strip() for s in text.splitlines() if 'num_ctx' in s or 'context_length' in s],
        })
    except Exception:
        pass
    if not sources:
        raise ValueError('no service implementation evidence')

    prompt = 'x ' * (context + 32)
    try:
        post(
            '/v1/chat/completions',
            {'model': model, 'messages': [{'role': 'user', 'content': prompt}], 'max_tokens': output},
        )
    except urllib.error.HTTPError as error:
        if error.code != 400:
            raise
        raw_err = error.read().decode('utf-8', 'replace')
        rejected = json.loads(raw_err)
    else:
        raise ValueError('over-context request was accepted')

    err_msg = ''
    if isinstance(rejected, dict):
        inner = rejected.get('error')
        err_msg = inner.get('message', '') if isinstance(inner, dict) else str(inner or '')
    match = _OVER_CTX_RE.search(err_msg)
    if not match:
        raise ValueError('over-context 400 error did not report measured token counts: ' + err_msg)
    prompt_tokens = int(match.group(1))
    reported_context = int(match.group(2))
    if prompt_tokens <= context:
        raise ValueError('negative prompt did not exceed context')
    if reported_context != context:
        raise ValueError('over-context error reported different context size')

    client_version = None
    try:
        from importlib.metadata import version as pkg_version
        client_version = pkg_version('ollama')
    except Exception:
        pass

    implementation = {
        'version': server_version,
        'client_version': client_version,
        'model_info': row,
        'ollama_show_parameters': params,
        'ollama_show_details': show.get('details'),
        'server_argv': argv,
        'source_files': sources,
    }
    negative = {
        'context': context,
        'prompt_tokens': prompt_tokens,
        'reported_context': reported_context,
        'http_status': 400,
        'error': rejected,
        'requested_max_tokens': output,
    }
    for name, value in [('implementation', implementation), ('negative_test', negative)]:
        (dest / (name + '.json')).write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'ok': True}))


if __name__ == '__main__':
    probe(sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5], sys.argv[6])
