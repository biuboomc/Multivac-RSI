"""The token proxy fixes rendering, truncation and sampling regardless of the client."""
import hashlib,json,threading,urllib.request
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import pytest
from rsiplat.harbor_runtime.token_sampling_proxy import TokenSampler,load_codec,make_handler

CODEC='''import json
def normalize_messages_for_qwen(messages):return [dict(m) for m in messages]
def fallback_render_prompt(messages,tools):return "|".join(m["content"] for m in messages)
def parse_qwen_tool_calls(text):
    if text.startswith("CALL "):return "",[{"name":"run","arguments":json.loads(text[5:])}]
    return text.replace("<think>","").replace("</think>",""),[]
'''


class Tokenizer:
    def apply_chat_template(self,messages,**kwargs):
        assert kwargs["add_generation_prompt"] is True
        return "".join(m["content"] for m in messages)
    def encode(self,text,add_special_tokens=False):return [ord(c) for c in text]


@pytest.fixture
def upstream():
    seen=[]
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body=json.loads(self.rfile.read(int(self.headers["content-length"])));seen.append((self.path,body))
            text="CALL {\"cmd\": \"ls\"}" if body["prompt"][-1]==ord("!") else "<think>x</think>42"
            data=json.dumps({"choices":[{"text":text,"finish_reason":"stop"}],"usage":{"completion_tokens":3}}).encode()
            self.send_response(200);self.send_header("content-length",str(len(data)));self.end_headers();self.wfile.write(data)
        def log_message(self,*a):pass
    server=ThreadingHTTPServer(("127.0.0.1",0),Handler);threading.Thread(target=server.serve_forever,daemon=True).start()
    try:yield f"http://127.0.0.1:{server.server_address[1]}/v1",seen
    finally:server.shutdown();server.server_close()


@pytest.fixture
def codec(tmp_path):
    path=tmp_path/"codec.py";path.write_text(CODEC)
    return load_codec(str(path),hashlib.sha256(CODEC.encode()).hexdigest())


FIXED={"max_tokens":4,"temperature":1.0,"top_p":0.95,"top_k":20}


def test_fixed_sampling_left_truncation_and_tool_calls(upstream,codec):
    url,seen=upstream
    sampler=TokenSampler(tokenizer=Tokenizer(),codec=codec,upstream=url,served_model="candidate",fixed=FIXED,
                         max_context=10,max_prompt=100,timeout_s=5)
    reply=sampler.complete({"messages":[{"role":"user","content":"abcdefghij"}],"temperature":0.0,"max_tokens":999})
    path,body=seen[-1]
    assert path=="/v1/completions" and body["prompt"]==[ord(c) for c in "efghij"]
    assert {k:body[k] for k in FIXED}==FIXED and body["skip_special_tokens"] is False
    assert reply["choices"][0]["message"]["content"]=="x42" and reply["usage"]["prompt_tokens"]==6
    call=sampler.complete({"messages":[{"role":"user","content":"go!"}]})["choices"][0]
    assert call["finish_reason"]=="tool_calls" and json.loads(call["message"]["tool_calls"][0]["function"]["arguments"])=={"cmd":"ls"}


def test_long_prompt_is_tokenized_from_its_tail_alone(upstream,codec):
    """A conversation far longer than the limit yields the ids truncation would."""
    url,seen=upstream
    sampler=TokenSampler(tokenizer=Tokenizer(),codec=codec,upstream=url,served_model="candidate",fixed=FIXED,
                         max_context=10,max_prompt=100,timeout_s=5)
    body="".join(chr(0x41+i%26) for i in range(5000))
    assert len(body)>(sampler.allowed_prompt+256)*4   # the windowed path, not the whole render
    sampler.complete({"messages":[{"role":"user","content":body}]})
    assert seen[-1][1]["prompt"]==[ord(c) for c in body][-sampler.allowed_prompt:]


def test_codec_pin_and_fixed_key_set_are_enforced(tmp_path,codec,upstream):
    path=tmp_path/"codec.py"
    with pytest.raises(SystemExit,match="sha256"):
        load_codec(str(path),"0"*64)
    with pytest.raises(ValueError):
        TokenSampler(tokenizer=Tokenizer(),codec=codec,upstream=upstream[0],served_model="m",
                     fixed={**FIXED,"seed":1},max_context=10,max_prompt=10,timeout_s=1)


def test_http_handler_requires_key_and_rejects_streaming(upstream,codec,tmp_path):
    sampler=TokenSampler(tokenizer=Tokenizer(),codec=codec,upstream=upstream[0],served_model="candidate",fixed=FIXED,
                         max_context=100,max_prompt=100,timeout_s=5)
    server=ThreadingHTTPServer(("127.0.0.1",0),make_handler(sampler,"k",tmp_path/"log.jsonl"))
    threading.Thread(target=server.serve_forever,daemon=True).start()
    base=f"http://127.0.0.1:{server.server_address[1]}/v1"
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    def post(payload,key):
        request=urllib.request.Request(base+"/chat/completions",json.dumps(payload).encode(),
                                       {"content-type":"application/json","authorization":f"Bearer {key}"})
        try:
            with opener.open(request,timeout=5) as response:return response.status,json.load(response)
        except urllib.error.HTTPError as error:return error.code,None
    try:
        message={"messages":[{"role":"user","content":"hi"}]}
        assert post(message,"wrong")[0]==401
        assert post({**message,"stream":True},"k")[0]==400
        status,reply=post(message,"k")
        assert status==200 and reply["model"]=="candidate"
        assert json.loads((tmp_path/"log.jsonl").read_text().splitlines()[0])["finish_reason"]=="stop"
    finally:server.shutdown();server.server_close()


def test_a_configured_system_prompt_heads_every_conversation(tmp_path,upstream,codec):
    """How a harness arrives when it is a harness and not part of the task statement."""
    url,seen=upstream
    def sampler(system=None):
        return TokenSampler(tokenizer=Tokenizer(),codec=codec,upstream=url,served_model="candidate",
                            fixed={"max_tokens":8,"temperature":1.0,"top_p":0.9,"top_k":20},max_context=4096,
                            max_prompt=4096,timeout_s=5,system=system)
    conversation={"messages":[{"role":"user","content":"solve this"}]}
    assert sampler().render(conversation)=="solve this"
    assert sampler("").render(conversation)=="solve this"
    assert sampler("ALWAYS CHECK").render(conversation)=="ALWAYS CHECKsolve this"
    # A system message the client already sent keeps its place, after the configured one:
    # it is the engine's own operating contract and belongs nearest the turns it governs.
    both=sampler("ALWAYS CHECK").render({"messages":[{"role":"system","content":"reply in JSON"},
                                                     {"role":"user","content":"solve this"}]})
    assert both=="ALWAYS CHECK\n\nreply in JSONsolve this"
    # The client's messages are not mutated on the way through.
    assert conversation["messages"]==[{"role":"user","content":"solve this"}]
