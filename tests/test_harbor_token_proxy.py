"""The token proxy fixes rendering, truncation and sampling regardless of the client."""
import hashlib,json,threading,urllib.request
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import pytest
from multivac_rsi_evals_harbor.harbor_runtime.token_sampling_proxy import TokenSampler,load_codec,make_handler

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
        # http.server decodes a header as latin-1, so a byte over 0x7f used to
        # make compare_digest raise TypeError: the handler thread died and the
        # caller got no answer where it should have got 401.
        assert post(message,"k\u00e9y")[0]==401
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


class TemplateTokenizer:
    """A Qwen-shaped chat template -- role markers, trimmed contents -- over one id per character."""
    def apply_chat_template(self,messages,**kwargs):
        if not any(m["role"]=="user" for m in messages):
            raise ValueError("No user query found in messages.")
        turns="".join(f"<|im_start|>{m['role']}\n{m['content'].strip()}<|im_end|>\n" for m in messages)
        return turns+("<|im_start|>assistant\n" if kwargs.get("add_generation_prompt") else "")
    def encode(self,text,add_special_tokens=False):return [ord(c) for c in text]


def transcript(turns):
    """A task statement, then alternating turns ending with the user's: an agent's growing conversation."""
    rows=[{"role":"user","content":"Find N."}]
    for i in range(turns):
        rows+=[{"role":"assistant","content":f"step {i}: "+"x"*40},{"role":"user","content":f"output {i}: "+"y"*40}]
    return {"messages":rows}


def template_sampler(url,codec,*,system=None,max_prompt=1000):
    return TokenSampler(tokenizer=TemplateTokenizer(),codec=codec,upstream=url,served_model="candidate",fixed=FIXED,
                        max_context=max_prompt+FIXED["max_tokens"],max_prompt=max_prompt,timeout_s=5,system=system)


def test_a_cut_prompt_keeps_its_system_message(upstream,codec):
    """A harness delivered as the system message reaches the model however long the transcript grows."""
    url,seen=upstream
    sampler=template_sampler(url,codec,system="  ALWAYS CHECK THE ANSWER\n")
    conversation=transcript(120)
    whole=sampler.render(conversation)
    assert len(whole)>(sampler.allowed_prompt+256)*4   # long enough for the windowed encoding
    record={}
    sampler.complete(conversation,record)
    prompt="".join(map(chr,seen[-1][1]["prompt"]))
    # The system message and the opening of the turn after it, then the end of the transcript.
    head="<|im_start|>system\nALWAYS CHECK THE ANSWER<|im_end|>\n<|im_start|>user\n"
    assert prompt.startswith(head) and whole.endswith(prompt[len(head):])
    assert len(prompt)==sampler.allowed_prompt
    assert record=={"truncated":True,"system_tokens":len(head)}
    # The engine's own system message is kept with it, after the configured one.
    sampler.complete({"messages":[{"role":"system","content":"reply in JSON"},*conversation["messages"]]},record)
    assert "".join(map(chr,seen[-1][1]["prompt"])).startswith(
        "<|im_start|>system\nALWAYS CHECK THE ANSWER\n\n\nreply in JSON<|im_end|>\n<|im_start|>user\n")
    # A prompt that fits is sent whole and is not counted as cut.
    short=transcript(2)
    sampler.complete(short,record)
    assert seen[-1][1]["prompt"]==[ord(c) for c in sampler.render(short)]
    assert record=={"truncated":False,"system_tokens":0}


def test_a_cut_without_a_system_message_keeps_the_tail_as_before(upstream,codec):
    url,seen=upstream
    sampler=template_sampler(url,codec)
    conversation,record=transcript(120),{}
    sampler.complete(conversation,record)
    assert seen[-1][1]["prompt"]==[ord(c) for c in sampler.render(conversation)][-sampler.allowed_prompt:]
    assert record=={"truncated":True,"system_tokens":0}


def test_every_request_is_logged_with_what_its_cut_did(upstream,codec,tmp_path):
    """Kept, cut and refused prompts are each a log row, and the evaluation counts them from those rows."""
    from multivac_rsi_evals_harbor.harbor_weights import proxy_prompts
    sampler=template_sampler(upstream[0],codec,system="S"*60,max_prompt=400)
    log=tmp_path/"proxy_requests.jsonl"
    server=ThreadingHTTPServer(("127.0.0.1",0),make_handler(sampler,None,log))
    threading.Thread(target=server.serve_forever,daemon=True).start()
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    def post(payload):
        request=urllib.request.Request(f"http://127.0.0.1:{server.server_address[1]}/v1/chat/completions",
                                       json.dumps(payload).encode(),{"content-type":"application/json"})
        try:
            with opener.open(request,timeout=5) as response:return response.status
        except urllib.error.HTTPError as error:return error.code
    try:
        assert post(transcript(1))==200
        assert post(transcript(20))==200
        # The engine's system message makes the head alone longer than the prompt allowed:
        # refused, never cut away.
        assert post({"messages":[{"role":"system","content":"C"*300},*transcript(1)["messages"]]})==502
    finally:server.shutdown();server.server_close()
    rows=[json.loads(line) for line in log.read_text().splitlines()]
    assert [(r["truncated"],r["system_tokens"],r.get("error")) for r in rows]==[
        (False,0,None),(True,len("<|im_start|>system\n"+"S"*60+"<|im_end|>\n<|im_start|>user\n"),None),
        (True,0,"PromptHeadError")]
    assert proxy_prompts(log)=={"requests":3,"truncated":2,"system_kept":1,"system_refused":1,"failed":1,
                                "finish_reasons":{"stop":2},"completion_tokens_total":6,
                                "completion_tokens_max":3,"prompt_tokens_max":400}


def test_an_empty_key_on_stdin_refuses_to_start(tmp_path,monkeypatch):
    """Asked for a key and given none, the proxy must not serve the cluster openly."""
    import io
    from multivac_rsi_evals_harbor.harbor_runtime import token_sampling_proxy as tsp
    config=tmp_path/"proxy.json"
    config.write_text(json.dumps({"tokenizer":"/nonexistent","codec":"/nonexistent","codec_sha256":"0"*64,
                                  "upstream":"http://127.0.0.1:1/v1","served_model":"candidate","fixed":FIXED,
                                  "max_context":8,"max_prompt":4,"log":str(tmp_path/"log.jsonl")}))
    monkeypatch.setattr(tsp.sys,"stdin",io.StringIO("   \n"))
    with pytest.raises(SystemExit,match="no key arrived"):
        tsp.main(["--config",str(config),"--access-key-stdin"])


class RecordingTokenizer(Tokenizer):
    """Keeps the keyword arguments the render was made with."""
    def __init__(self):self.calls=[]
    def apply_chat_template(self,messages,**kwargs):
        self.calls.append(kwargs)
        return super().apply_chat_template(messages,**kwargs)


def test_the_render_is_the_template_default_with_no_thinking_override(codec):
    """The Agent's own data generation has to render the same way, so what this
    passes is a contract and not an implementation detail: the template's own
    default decides thinking, and nothing here overrides it."""
    tokenizer=RecordingTokenizer()
    sampler=TokenSampler(tokenizer=tokenizer,codec=codec,upstream="http://127.0.0.1:1/v1",served_model="candidate",
                         fixed=FIXED,max_context=1000,max_prompt=500,timeout_s=5)
    sampler.render({"messages":[{"role":"user","content":"Find N."}]})
    assert tokenizer.calls==[{"tokenize":False,"add_generation_prompt":True}]
