"""OpenAI chat endpoint that renders with the model tokenizer and samples tokens.

An evaluated agent talks to this proxy instead of the inference server's chat
endpoint, so prompt rendering, prompt truncation and decoding parameters are
fixed by the evaluation rather than by the server or the agent. The proxy:

* normalizes messages and parses tool calls with a configured codec module
  (for example a benchmark's own proxy source, pinned by sha256);
* renders the prompt with the tokenizer's chat template, falling back to the
  codec's renderer, and keeps the last ``allowed_prompt`` tokens;
* samples from an OpenAI-compatible ``/completions`` endpoint with token-id
  prompts and the configured fixed sampling parameters, ignoring any the
  client sends except ``stop``.

Run under an interpreter whose ``transformers`` can load the tokenizer. The
upstream endpoint must be reachable without a proxy.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import secrets
import sys
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

FIXED_KEYS = ("max_tokens", "temperature", "top_p", "top_k")


def load_codec(path: str, sha256: str):
    source = Path(path)
    if hashlib.sha256(source.read_bytes()).hexdigest() != sha256:
        raise SystemExit("codec module differs from its configured sha256")
    spec = importlib.util.spec_from_file_location("rsiplat_harbor_codec", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for name in ("normalize_messages_for_qwen", "parse_qwen_tool_calls", "fallback_render_prompt"):
        if not callable(getattr(module, name, None)):
            raise SystemExit(f"codec module lacks {name}")
    return module


class TokenSampler:
    def __init__(self, *, tokenizer, codec, upstream: str, served_model: str, fixed: dict[str, Any],
                 max_context: int, max_prompt: int, timeout_s: float, extra_body: dict[str, Any] | None = None):
        if set(fixed) != set(FIXED_KEYS):
            raise ValueError(f"fixed sampling must set exactly {FIXED_KEYS}")
        self.tokenizer, self.codec = tokenizer, codec
        self.upstream, self.served_model = upstream.rstrip("/"), served_model
        self.fixed, self.timeout_s = dict(fixed), timeout_s
        self.allowed_prompt = max(1, min(int(max_prompt), int(max_context) - int(fixed["max_tokens"])))
        self.extra_body = dict(extra_body or {})
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def render(self, payload: dict[str, Any]) -> str:
        messages = self.codec.normalize_messages_for_qwen(payload.get("messages") or [])
        tools = payload.get("tools") or []
        try:
            kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
            if tools:
                kwargs["tools"] = tools
            return self.tokenizer.apply_chat_template(messages, **kwargs)
        except Exception:
            return self.codec.fallback_render_prompt(messages, tools)

    def sample(self, token_ids: list[int], stop) -> dict[str, Any]:
        body = {"model": self.served_model, "prompt": token_ids, "n": 1, "stream": False,
                "skip_special_tokens": False, **self.extra_body, **self.fixed}
        if stop:
            body["stop"] = stop
        request = urllib.request.Request(self.upstream + "/completions", json.dumps(body).encode(),
                                         {"Content-Type": "application/json"})
        with self._opener.open(request, timeout=self.timeout_s) as response:
            return json.load(response)

    def complete(self, payload: dict[str, Any]) -> dict[str, Any]:
        token_ids = self.tokenizer.encode(self.render(payload), add_special_tokens=False)
        if len(token_ids) > self.allowed_prompt:
            token_ids = token_ids[-self.allowed_prompt:]
        started = time.time()
        upstream = self.sample(token_ids, payload.get("stop"))
        choice = upstream["choices"][0]
        content, calls = self.codec.parse_qwen_tool_calls(choice.get("text") or "")
        message: dict[str, Any] = {"role": "assistant", "content": content}
        finish = "length" if choice.get("finish_reason") == "length" else "stop"
        if calls:
            message["tool_calls"] = [{"id": f"call_{int(started * 1000)}_{i}", "type": "function",
                                      "function": {"name": c["name"], "arguments": json.dumps(c["arguments"])}}
                                     for i, c in enumerate(calls)]
            finish = "tool_calls"
        usage = upstream.get("usage") or {}
        completion_tokens = int(usage.get("completion_tokens") or 0)
        return {"id": f"chatcmpl-{secrets.token_hex(8)}", "object": "chat.completion", "created": int(time.time()),
                "model": self.served_model, "choices": [{"index": 0, "message": message, "finish_reason": finish}],
                "usage": {"prompt_tokens": len(token_ids), "completion_tokens": completion_tokens,
                          "total_tokens": len(token_ids) + completion_tokens}}


def make_handler(sampler: TokenSampler, access_key: str | None, log_path: Path | None):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, code, obj):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path.rstrip("/").endswith("/models"):
                self._send(200, {"object": "list", "data": [{"id": sampler.served_model, "object": "model"}]})
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self):
            if access_key and self.headers.get("authorization", "") != f"Bearer {access_key}":
                self._send(401, {"error": "unauthorized"})
                return
            if not self.path.rstrip("/").endswith("/chat/completions"):
                self._send(404, {"error": "only /v1/chat/completions is supported"})
                return
            try:
                payload = json.loads(self.rfile.read(int(self.headers.get("content-length", 0))) or b"{}")
            except json.JSONDecodeError as error:
                self._send(400, {"error": f"invalid JSON: {error}"})
                return
            if payload.get("stream"):
                self._send(400, {"error": "stream=true is not supported"})
                return
            started = time.time()
            try:
                response = sampler.complete(payload)
            except urllib.error.HTTPError as error:
                self._send(error.code, {"error": error.read().decode(errors="replace")[:500]})
                return
            except Exception as error:
                self._send(502, {"error": f"{type(error).__name__}: {error}"})
                return
            if log_path is not None:
                usage = response["usage"]
                with log_path.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps({"ts": started, "latency_s": round(time.time() - started, 3),
                        "prompt_tokens": usage["prompt_tokens"], "completion_tokens": usage["completion_tokens"],
                        "finish_reason": response["choices"][0]["finish_reason"]}) + "\n")
            self._send(200, response)

        def log_message(self, *args):
            pass
    return Handler


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="JSON: tokenizer, codec, codec_sha256, upstream, "
                        "served_model, fixed, max_context, max_prompt, timeout_s, extra_body, port, log")
    parser.add_argument("--access-key-stdin", action="store_true")
    args = parser.parse_args(argv)
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    access_key = sys.stdin.readline().strip() if args.access_key_stdin else None
    from transformers import AutoTokenizer
    sampler = TokenSampler(tokenizer=AutoTokenizer.from_pretrained(config["tokenizer"]),
                           codec=load_codec(config["codec"], config["codec_sha256"]), upstream=config["upstream"],
                           served_model=config["served_model"], fixed=config["fixed"],
                           max_context=config["max_context"], max_prompt=config["max_prompt"],
                           timeout_s=float(config.get("timeout_s", 1800)), extra_body=config.get("extra_body"))
    server = ThreadingHTTPServer((config.get("bind", "127.0.0.1"), int(config.get("port", 0))),
                                 make_handler(sampler, access_key, Path(config["log"]) if config.get("log") else None))
    server.daemon_threads = True
    print(json.dumps({"listening": f"http://{server.server_address[0]}:{server.server_address[1]}/v1"}), flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
