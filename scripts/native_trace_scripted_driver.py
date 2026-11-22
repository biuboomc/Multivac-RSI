"""Loopback-only scripted driver for native evidence infrastructure checks."""
import argparse
import http.server
import json
from pathlib import Path
import shlex
import time

parser = argparse.ArgumentParser()
parser.add_argument("--port", type=int, required=True)
parser.add_argument("--receipt", type=Path, required=True)
args = parser.parse_args()
observed = {"requests": 0, "tool_result_received": False}
def record(value):
    temporary = args.receipt.with_suffix(".tmp")
    temporary.write_text(json.dumps(value))
    temporary.replace(args.receipt)
command = "python3 -c " + shlex.quote(
    "import os,json; from multivac_rsi.agent_gate import call_gate,gate_endpoint_from_env; "
    "print(json.dumps({'gate_token_env_present':bool(os.getenv('RSI_AGENT_GATE_TOKEN')),"
    "'driver_key_env_present':bool(os.getenv('OPENAI_API_KEY'))})); "
    "print(json.dumps(call_gate(gate_endpoint_from_env(),{'op':'ping'})))")

class Driver(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        observed["requests"] += 1
        results = [message for message in request.get("messages", []) if message.get("role") == "tool"]
        if results:
            observed["tool_result_received"] = "pong" in json.dumps(results)
            delta, finish = {"role": "assistant", "content": "Native trace infrastructure check finished."}, "stop"
        else:
            delta = {"role": "assistant", "tool_calls": [{"index": 0, "id": "native-trace-call", "type": "function",
                "function": {"name": "bash", "arguments": json.dumps({"command": command, "description": "Infrastructure ping only"})}}]}
            finish = "tool_calls"
        record(observed)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for body in (
            {"id": "diagnostic", "object": "chat.completion.chunk", "created": int(time.time()), "model": "diagnostic-driver",
             "choices": [{"index": 0, "delta": delta, "finish_reason": None}]},
            {"id": "diagnostic", "object": "chat.completion.chunk", "created": int(time.time()), "model": "diagnostic-driver",
             "choices": [{"index": 0, "delta": {}, "finish_reason": finish}], "usage": {"prompt_tokens": 32, "completion_tokens": 32, "total_tokens": 64}},
        ):
            self.wfile.write(("data: " + json.dumps(body) + "\n\n").encode())
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()

args.receipt.parent.mkdir(parents=True, exist_ok=True)
with http.server.ThreadingHTTPServer(("127.0.0.1", args.port), Driver) as server:
    record({**observed, "ready": True})
    server.serve_forever()
