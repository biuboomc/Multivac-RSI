"""Serve authenticated, cluster-internal TTS/ASR using the pinned benchmark backends."""
import argparse
import base64
from contextlib import ExitStack
import hashlib
import io
import ipaddress
import json
import math
import os
from pathlib import Path
import secrets
import signal
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request
import wave


def request(url, token, data=None, timeout=20):
    headers = {'Content-Type': 'application/json'}
    if token:
        headers['Authorization'] = 'Bearer ' + token
    body = None if data is None else json.dumps(data).encode()
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(urllib.request.Request(url, data=body, headers=headers), timeout=timeout) as response:
        return response.read()


def ready(url, token, processes, stopped):
    end = time.monotonic() + 1200
    while time.monotonic() < end and not stopped.is_set():
        if any(p.poll() is not None for p in processes):
            raise RuntimeError('A speech service exited during startup; see its private log')
        try:
            return json.loads(request(url, token, timeout=4))
        except (OSError, ValueError):
            stopped.wait(2)
    raise TimeoutError('Speech service readiness deadline')


def stop(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(15)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def auth_required(url):
    try:
        request(url, None)
    except urllib.error.HTTPError as error:
        if error.code == 401:
            return
        raise
    raise RuntimeError('Speech endpoint accepted an unauthenticated request')


def cluster_ipv4(value):
    """The service runs on a pod interface. RFC 6598 shared space is used by some CNIs."""
    address = ipaddress.IPv4Address(value)
    internal = address.is_private or address in ipaddress.IPv4Network('100.64.0.0/10')
    return internal and not (address.is_loopback or address.is_unspecified or address.is_multicast or address.is_reserved or address.is_link_local)


def tts_command(repo, model, key, work, host, device, replica_id):
    return ['/opt/train/bin/python', 'services/tts/server.py', '--model-dir', str(model),
            '--cosyvoice-repo', str(repo/'third_party/models/CosyVoice/source'),
            '--voice-catalog', str(repo/'assets/voices/catalog/voice_catalog.json'),
            '--voice-binding-manifest', str(repo/'assets/voices/bindings.json'), '--cache-dir', str(work/'tts-cache'),
            '--device', 'cuda:0' if device=='cuda' else 'cpu', '--torch-num-threads', '4',
            '--host', host, '--port', '22986', '--advertise-host', host, '--api-key-file', str(key),
            '--endpoint-file', str(work/'tts.json'), '--replica-id', replica_id]


def round_trip(repo, case_id, tts_url, tts_key, asr_url, asr_key, work):
    bindings = json.loads((repo / 'assets/voices/bindings.json').read_text())
    rows = [r for r in bindings['bindings'] if r['case_id'] == case_id]
    if not rows:
        raise ValueError('The development case has no official voice bindings')
    common = {'run_namespace': 'deploy-' + secrets.token_hex(8), 'case_id': case_id}
    profiles = [{'user_id': r['oracle_user_id'], 'voice_id': r['voice_id']} for r in rows]
    registered = json.loads(request(tts_url + '/mu/v1/tts/cases/register', tts_key,
        {**common,'assignment_seed':bindings['assignment_seed'],'profiles':profiles}, timeout=300))
    session = {**common, 'registration_id': registered['registration_id']}
    try:
        start=time.monotonic()
        pcm = request(tts_url + '/mu/v1/tts/synthesize', tts_key,
            {**session, 'voice_id': profiles[0]['voice_id'], 'text': 'The morning train leaves at nine.'}, timeout=600)
        tts_seconds=time.monotonic()-start
    finally:
        request(tts_url + '/mu/v1/tts/cases/release', tts_key, session)
    if len(pcm) < 3200 or len(pcm) % 2:
        raise RuntimeError('TTS did not return a complete PCM utterance')
    audio = io.BytesIO()
    with wave.open(audio, 'wb') as writer:
        writer.setparams((1,2,16000,0,'NONE','not compressed'))
        writer.writeframes(pcm)
    wav = audio.getvalue()
    (work/'speech-probe.wav').write_bytes(wav)
    payload = {'model':'gpt-audio-1.5','messages':[{'role':'user','content':[
        {'type':'input_audio','input_audio':{'format':'wav','data':base64.b64encode(wav).decode()}}]}]}
    start=time.monotonic()
    answer=json.loads(request(asr_url+'/v1/chat/completions',asr_key,payload,timeout=300))
    asr_seconds=time.monotonic()-start
    transcript=json.loads(answer['choices'][0]['message']['content'])
    (work/'speech-probe-asr.json').write_text(json.dumps(transcript,indent=2)+'\n')
    text=transcript.get('text') or transcript.get('transcript') or transcript.get('asr_text')
    if not isinstance(text,str) or not text.strip():
        raise RuntimeError('ASR returned no transcript for synthesized speech')
    return {'pcm_seconds':len(pcm)/32000,'pcm_sha256':hashlib.sha256(pcm).hexdigest(),
            'tts_seconds':round(tts_seconds,2),'asr_seconds':round(asr_seconds,2),
            'asr_backend':answer.get('asr_backend'),'probe_transcript':text}


def main():
    parser=argparse.ArgumentParser()
    for name in ('repo','tts-model','asr-model','tts-key-file','asr-key-file','work'):
        parser.add_argument('--'+name,required=True,type=Path)
    parser.add_argument('--probe-case',required=True)
    parser.add_argument('--device',choices=('cuda','cpu'),default='cuda')
    parser.add_argument('--replica-id',default=os.environ.get('RJOB_REPLICA_NAME') or socket.gethostname())
    parser.add_argument('--advertise-host',default=os.environ.get('POD_IP') or os.environ.get('RJOB_POD_IP') or socket.gethostbyname(socket.gethostname()))
    parser.add_argument('--ttl-hours',type=float,default=48)
    args=parser.parse_args()
    if not cluster_ipv4(args.advertise_host) or not math.isfinite(args.ttl_hours) or args.ttl_hours<=0:
        raise ValueError('An internal IP and positive service lifetime are required')
    with socket.socket(socket.AF_INET,socket.SOCK_STREAM) as interface:
        interface.bind((args.advertise_host,0))
    os.umask(0o077)
    work=args.work.resolve(); work.mkdir(parents=True,exist_ok=True)
    owner=work.stat()
    if os.geteuid()==0 and owner.st_uid!=0:
        os.setgroups([]);os.setgid(owner.st_gid);os.setuid(owner.st_uid)
    if os.geteuid()!=owner.st_uid:
        raise PermissionError('Speech worker must own its private state directory')
    service_home=work/'service-home';service_home.mkdir(mode=0o700,exist_ok=True)
    repo=args.repo.resolve(); key=args.asr_key_file.read_text().strip(); voice_key=args.tts_key_file.read_text().strip()
    if not key or not voice_key or key==voice_key:
        raise ValueError('Two distinct scoped speech credentials are required')
    stopped=threading.Event()
    for sig in (signal.SIGINT,signal.SIGTERM):signal.signal(sig,lambda *_:stopped.set())
    tts_url='http://'+args.advertise_host+':22986'; asr_url='http://'+args.advertise_host+':22987'
    local_asr='http://127.0.0.1:18991'; processes=[]
    def state(phase,**fields):
        tmp=work/'.status.tmp'; tmp.write_text(json.dumps({'phase':phase,'at':time.time(),**fields},indent=2)+'\n');tmp.replace(work/'status.json')
    env={**os.environ,'HOME':str(service_home),'XDG_CACHE_HOME':str(service_home/'.cache'),
         'HF_HUB_OFFLINE':'1','HF_HOME':str(work/'hf-cache'),'TRANSFORMERS_OFFLINE':'1',
         'MU_BENCH_COSYVOICE_OFFLINE_TEXT':'1','NO_PROXY':'localhost,127.0.0.1,'+args.advertise_host,
         'no_proxy':'localhost,127.0.0.1,'+args.advertise_host,'OMP_NUM_THREADS':'4','PYTHONUNBUFFERED':'1'}
    try:
        with ExitStack() as stack:
            def launch(name,argv,extra=None):
                stream=stack.enter_context((work/(name+'.log')).open('a'))
                proc=subprocess.Popen(argv,cwd=repo,env={**env,**(extra or {})},stdout=stream,stderr=subprocess.STDOUT)
                stack.callback(stop,proc);processes.append(proc)
            state('starting',device=args.device)
            launch('asr',['/opt/mu-asr/bin/python','services/asr/server.py','--host','127.0.0.1','--port','18991','--preload'],
                   {'FW_MODEL_PATH':str(args.asr_model),'FW_DEVICE':args.device,'FW_COMPUTE_TYPE':'float16' if args.device=='cuda' else 'int8',
                    'LD_LIBRARY_PATH':'/opt/train/lib/python3.10/site-packages/nvidia/cudnn/lib:/opt/train/lib/python3.10/site-packages/nvidia/cublas/lib:'+env.get('LD_LIBRARY_PATH','')})
            # The upstream ASR process is loopback-only. Its bearer-authenticated front
            # forwards exclusively to that process, including for non-audio requests.
            launch('asr-auth',['/opt/mu-eval/bin/python','services/gateway.py','--host',args.advertise_host,'--port','22987'],
                   {'MUBENCH_GATEWAY_KEY':key,'ASR_BASE_URL':local_asr,'TEXT_BASE_URL':local_asr,'TEXT_API_KEY':secrets.token_urlsafe(32)})
            launch('tts',tts_command(repo,args.tts_model,args.tts_key_file,work,args.advertise_host,args.device,args.replica_id))
            ready(local_asr+'/health',None,processes,stopped);ready(asr_url+'/health',key,processes,stopped)
            ready(tts_url+'/health/ready',voice_key,processes,stopped)
            auth_required(asr_url+'/health');auth_required(tts_url+'/mu/v1/tts/capabilities')
            proof=round_trip(repo,args.probe_case,tts_url,voice_key,asr_url,key,work)
            state('ready',device=args.device,tts_discovery=str(work/'tts.json'),asr_base_url=asr_url+'/v1',round_trip=proof)
            end=time.monotonic()+3600*args.ttl_hours
            while time.monotonic()<end and not stopped.wait(10):
                if any(p.poll() is not None for p in processes):raise RuntimeError('A speech process stopped')
        state('stopped')
    except BaseException as exc:
        state('failed',error=type(exc).__name__+': '+str(exc)[:300]);raise


if __name__=='__main__':main()
