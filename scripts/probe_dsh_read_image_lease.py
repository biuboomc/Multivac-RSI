"""Inside a lease, under the process boundary: can a DSH session show its model an image?

Runs DSH (the SDK in the agent-runner image, the platform glue from
``PYTHONPATH``) once per ``RSI_DSH_FILE_TOOLS`` mode against a scripted
OpenAI-compatible stub on loopback: the stub asks for ``read_image`` on a PNG,
then for ``write``, then finishes. It records each request's tool list and
whether a request carried an image part. No model, no credential, no network.

    python3 probe_dsh_read_image_lease.py OUT_DIR [MODE ...]
"""
import base64
import ctypes
import errno
import http.server
import json
import os
from pathlib import Path
import platform
import struct
import sys
import threading
import time
import zlib


def png(width=96, height=64):
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    rows = b"".join(b"\x00" + b"".join(bytes(((x * 5) % 256, (y * 4) % 256, ((x + y) * 3) % 256))
                                         for x in range(width)) for y in range(height))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))


def landlock_abi():
    libc = ctypes.CDLL(None, use_errno=True)
    value = libc.syscall(444, 0, 0, 1)
    return value if value >= 0 else -ctypes.get_errno()


def link_checks(root):
    """The kernel fact the modes depend on, measured directly in a writable root."""
    root.mkdir(parents=True, exist_ok=True)
    (root / "a").mkdir(); (root / "b").mkdir(); (root / "a" / "f").write_text("x")
    out = {}
    for name, target in (("same_directory", root / "a" / "g"), ("cross_directory", root / "b" / "g")):
        try:
            os.link(root / "a" / "f", target)
            out[name] = "ok"
        except OSError as error:
            out[name] = errno.errorcode.get(error.errno, str(error.errno))
    (root / "c").symlink_to("a")
    try:
        os.link(root / "a" / "f", root / "c" / "h")
        out["through_symlinked_directory"] = "ok"
    except OSError as error:
        out["through_symlinked_directory"] = errno.errorcode.get(error.errno, str(error.errno))
    return out


class Stub(http.server.BaseHTTPRequestHandler):
    requests = []

    def log_message(self, *args):
        pass

    def do_GET(self):
        self.send_response(404); self.end_headers()

    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        messages = request.get("messages") or []
        images, tool_results = [], []
        for message in messages:
            content = message.get("content")
            parts = content if isinstance(content, list) else []
            for part in parts:
                if isinstance(part, dict) and part.get("type") == "image_url":
                    url = (part.get("image_url") or {}).get("url", "")
                    images.append({"role": message.get("role"), "prefix": url[:22], "chars": len(url)})
            if message.get("role") == "tool":
                text = content if isinstance(content, str) else json.dumps(content)
                tool_results.append(text[:500])
        tools = sorted(t.get("function", {}).get("name", "") for t in request.get("tools") or [])
        Stub.requests.append({"tools": tools, "roles": [m.get("role") for m in messages],
                              "image_parts": images, "tool_results": tool_results})
        if len(tool_results) == 0:
            call = {"name": "read_image", "arguments": json.dumps({"file_path": "spectra/B0.png"})}
        elif len(tool_results) == 1:
            call = {"name": "write", "arguments": json.dumps({"file_path": "probe-write.txt", "content": "x\n"})}
        else:
            call = None
        delta = ({"role": "assistant", "content": "probe finished"} if call is None else
                 {"role": "assistant", "tool_calls": [{"index": 0, "id": "call-%d" % len(Stub.requests),
                                                       "type": "function", "function": call}]})
        finish = "stop" if call is None else "tool_calls"
        chunks = [{"id": "probe", "object": "chat.completion.chunk", "created": int(time.time()), "model": "probe-vision",
                   "choices": [{"index": 0, "delta": delta, "finish_reason": None}]},
                  {"id": "probe", "object": "chat.completion.chunk", "created": int(time.time()), "model": "probe-vision",
                   "choices": [{"index": 0, "delta": {}, "finish_reason": finish}],
                   "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20}}]
        if request.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for body in chunks:
                self.wfile.write(("data: " + json.dumps(body) + "\n\n").encode())
            self.wfile.write(b"data: [DONE]\n\n")
        else:
            message = dict(delta); message.pop("index", None)
            for call_row in message.get("tool_calls") or ():
                call_row.pop("index", None)
            body = json.dumps({"id": "probe", "object": "chat.completion", "created": int(time.time()),
                               "model": "probe-vision", "choices": [{"index": 0, "message": message,
                                                                     "finish_reason": finish}],
                               "usage": chunks[1]["usage"]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        self.wfile.flush()


def layout(profile):
    root = profile / "attachments/v1"
    if not root.exists():
        return {"exists": False}
    objects = root / "objects"
    shards = list(objects.iterdir()) if objects.is_dir() else []
    return {"exists": True, "shards": len(shards), "symlinked_shards": sum(1 for s in shards if s.is_symlink()),
            "files_in_tmp": sorted(p.name[:16] for p in (root / "tmp").iterdir()) if (root / "tmp").is_dir() else [],
            "objects": sorted(str(p.relative_to(objects))[:24] for p in objects.rglob("*") if p.is_file())}


def run_mode(base, mode, port):
    from rsiplat.runner.engines import DshHarness
    workdir = base / mode / "work"
    (workdir / "spectra").mkdir(parents=True)
    (workdir / "spectra/B0.png").write_bytes(png())
    os.environ.update({"RSI_DSH_FILE_TOOLS": mode, "RSI_MAX_TOKENS": "1024", "DSH_PERMISSION_MODE": "danger-full-access",
                       "RSI_DSH_WEB_TOOLS": "disabled", "RSI_TURN_TIMEOUT_S": "300", "RSI_AGENT_TIMEOUT_S": "120"})
    Stub.requests = []
    driver = {"kind": "local_serve", "base_url": "http://127.0.0.1:%d/v1" % port, "model": "probe-vision",
              "api_protocol": "chat_completions", "output_limit_parameter": "max_tokens", "image_input": True,
              "timeout_s": 120}
    harness = DshHarness()
    started = time.time()
    harness.start(workdir=workdir, config={"agent_driver": driver})
    try:
        result = harness.run_turn("Probe: follow the scripted tool calls.", session_id="probe-" + mode)
        profile = harness._surface.paths.profile
        store = layout(profile)
    finally:
        harness.stop()
    return {"mode": mode, "status": result.status, "error": (result.error or "")[:600],
            "seconds": round(time.time() - started, 1), "requests": Stub.requests,
            "image_reached_model": any(r["image_parts"] for r in Stub.requests),
            "write_created_file": (workdir / "probe-write.txt").exists(), "attachment_store": store,
            "removed_by": DshHarness.image_tool_removed_by({"RSI_DSH_FILE_TOOLS": mode})}


def main():
    out = Path(sys.argv[1]); modes = sys.argv[2:] or ["native", "shell", "shell_with_read"]
    out.mkdir(parents=True, exist_ok=False)
    os.environ["TMPDIR"] = str(out / "tmp"); (out / "tmp").mkdir()
    status = Path("/proc/self/status").read_text()
    receipt = {"kernel": platform.release(), "landlock_abi": landlock_abi(),
               "no_new_privs": next((l.split()[1] for l in status.splitlines() if l.startswith("NoNewPrivs")), None),
               "links": link_checks(out / "links")}
    import deepseek_harness, rsiplat
    from rsiplat.runner.engines import _dsh_runtime_version
    receipt["dsh_runtime"] = _dsh_runtime_version(); receipt["rsiplat_from"] = str(Path(rsiplat.__file__).parent)
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Stub)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    receipt["modes"] = []
    for mode in modes:
        try:
            receipt["modes"].append(run_mode(out / "modes", mode, server.server_address[1]))
        except Exception as error:  # recorded, the next mode still runs
            receipt["modes"].append({"mode": mode, "exception": "%s: %s" % (type(error).__name__, str(error)[:600])})
    server.shutdown()
    print("PROBE_RECEIPT " + json.dumps(receipt))


if __name__ == "__main__":
    main()
