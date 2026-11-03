"""Fresh SGLang service evidence. Fixed infrastructure tests, not research iterations.

Runs inside the deployment, on the contract's probe command line
(base, model, context, output, pid_file, destination), and writes the same two
artifacts the receipt freezes for any implementation: what is serving, and a
negative test showing the prompt bound refused rather than quietly applied.

Two things differ from the vLLM probe, and both are SGLang's rather than a
preference. ``/tokenize`` takes a prompt *string* (``TokenizeRequest`` has
``prompt``, not ``messages``), so the count below is the raw text's and not the
chat-rendered prompt's; a chat template only ever adds tokens, so a raw count
over the context proves the chat form is over it too, which is all the negative
test needs. And the code that enforces the bound is not under
``entrypoints/openai`` as it is in vLLM: the length check lives in
``srt/managers/tokenizer_manager.py`` and the mapping to HTTP 400 in
``srt/entrypoints/openai/serving_base.py``, so the source evidence is collected
from both trees.
"""
import hashlib
import json
from pathlib import Path
import sys
import urllib.request
import urllib.error

#: Where the bound is really enforced, and what to quote from each file.
EVIDENCE_TREES = ('srt/managers', 'srt/entrypoints/openai')
EVIDENCE_MARKERS = ('allow_auto_truncate', 'context_len')
QUOTED = ('allow_auto_truncate', 'context_len', 'status_code=400')


def probe(base, model, context, output, pid_file, destination):
    import sglang
    dest = Path(destination)
    dest.mkdir()
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    def post(path, value):
        req = urllib.request.Request(base+path, data=json.dumps(value).encode(), headers={'Content-Type':'application/json'})
        return json.load(opener.open(req, timeout=120))
    models = json.load(opener.open(base+'/v1/models', timeout=15))
    row = next(r for r in models['data'] if r['id']==model)
    if row['max_model_len'] != context:
        raise ValueError('service context differs')
    pid = int(Path(pid_file).read_text())
    argv = [p.decode() for p in Path('/proc',str(pid),'cmdline').read_bytes().split(b'\0') if p]
    if argv[argv.index('--context-length')+1] != str(context):
        raise ValueError('process context differs')
    # The refusal below is only a bound if truncation is off, and off is the
    # default, so its absence from the real command line is part of the proof.
    if any(a.split('=',1)[0]=='--allow-auto-truncate' for a in argv):
        raise ValueError('service truncates instead of enforcing the prompt bound')
    package = Path(sglang.__file__).parent
    sources = []
    for tree in EVIDENCE_TREES:
        for path in sorted((package/tree).rglob('*.py')):
            text = path.read_text()
            if not any(marker in text for marker in EVIDENCE_MARKERS):
                continue
            sources.append({'file':path.relative_to(package).as_posix(), 'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
                            'relevant_lines':[s.strip() for s in text.splitlines() if any(q in s for q in QUOTED)]})
    if not sources:
        raise ValueError('no service implementation evidence')
    prompt = 'x '*(context+16)
    tokenized = post('/tokenize', {'model':model,'prompt':prompt})
    count = tokenized['count']
    if count <= context:
        raise ValueError('negative prompt did not exceed context')
    if tokenized['max_model_len'] != context:
        raise ValueError('tokenizer context differs')
    try:
        post('/v1/chat/completions', {'model':model,'messages':[{'role':'user','content':prompt}],'max_tokens':output})
    except urllib.error.HTTPError as error:
        if error.code != 400:
            raise
        rejected = json.loads(error.read())
    else:
        raise ValueError('over-context request was accepted')
    for name, value in [('implementation', {'version':sglang.__version__,'model_info':row,'server_argv':argv,'source_files':sources}),
                        ('negative_test', {'context':context,'prompt_tokens':count,'http_status':400,'error':rejected,
                                           'requested_max_tokens':output})]:
        (dest/(name+'.json')).write_text(json.dumps(value,indent=2)+'\n')
    print(json.dumps({'ok':True}))


if __name__ == '__main__':
    probe(sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]),sys.argv[5],sys.argv[6])
