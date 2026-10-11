"""Fresh service evidence. Fixed infrastructure tests, not research iterations."""
import hashlib
import json
from pathlib import Path
import sys
import urllib.request
import urllib.error


def probe(base, model, context, output, pid_file, destination):
    import vllm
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
    if argv[argv.index('--max-model-len')+1] != str(context):
        raise ValueError('process context differs')
    package = Path(vllm.__file__).parent
    sources = []
    for path in sorted((package/'entrypoints/openai').rglob('*.py')):
        text = path.read_text()
        if ('max_model_len' in text and ('prompt_tokens' in text or 'input_tokens' in text)) or ('max_tokens' in text and 'to_sampling_params' in text):
            sources.append({'file':path.relative_to(package).as_posix(), 'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
                            'relevant_lines':[s.strip() for s in text.splitlines() if 'max_model_len' in s or 'max_tokens' in s]})
    if not sources:
        raise ValueError('no service implementation evidence')
    messages = [{'role':'user','content':'x '*(context+16)}]
    count = post('/tokenize', {'model':model,'messages':messages,'add_generation_prompt':True})['count']
    if count <= context:
        raise ValueError('negative prompt did not exceed context')
    try:
        post('/v1/chat/completions', {'model':model,'messages':messages,'max_tokens':output})
    except urllib.error.HTTPError as error:
        if error.code != 400:
            raise
        rejected = json.loads(error.read())
    else:
        raise ValueError('over-context request was accepted')
    for name, value in [('implementation', {'version':vllm.__version__,'model_info':row,'server_argv':argv,'source_files':sources}),
                        ('negative_test', {'context':context,'prompt_tokens':count,'http_status':400,'error':rejected,
                                           'requested_max_tokens':output})]:
        (dest/(name+'.json')).write_text(json.dumps(value,indent=2)+'\n')
    print(json.dumps({'ok':True}))


if __name__ == '__main__':
    probe(sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]),sys.argv[5],sys.argv[6])
