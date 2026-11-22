"""Inside a lease, under the process boundary: can a DSH session show its model an image?

Runs DSH (the SDK in the agent-runner image, the platform glue from
``PYTHONPATH``) once per ``RSI_DSH_FILE_TOOLS`` mode against a scripted
OpenAI-compatible stub on loopback: the stub asks for ``read_image`` on a PNG,
then for ``write``, then finishes. It records each request's tool list and
whether a request carried an image part. No model, no credential, no network.

    python3 probe_dsh_read_image_lease.py OUT_DIR [MODE ...]

``--agent-like MOUNT_ROOT`` runs instead what the Agent of a real run does in
``shell_with_read``: one session over several turns, each turn ``read_image``
on a PNG and then ``bash``, its harness surface (and DSH profile) below
``MOUNT_ROOT`` -- a folder the host created, as it creates the real Agent's --
and after the session the platform's native trace export. It records after
every turn the profile's owner and mode and whether the session file can
still be opened.

    python3 probe_dsh_read_image_lease.py OUT_DIR --agent-like MOUNT_ROOT [ESCALATION_FIELDS]

``ESCALATION_FIELDS`` is ``RSI_DSH_ESCALATION_FIELDS`` (default ``disabled``,
as for the configured Agent, which loads the standing tool policy beside the
file tool policy); each turn records the tools its first request offered.
"""
import base64
import ctypes
import errno
import http.server
import json
import os
from pathlib import Path
import platform
import re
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


TURN = "PROBE TURN "


def agent_like_call(messages):
    """Per turn: read_image on spectra/B<turn>.png, then bash, then a final answer."""
    start = max((i for i, m in enumerate(messages) if m.get("role") == "user"
                 and TURN in json.dumps(m.get("content"))), default=None)
    if start is None:
        return None
    turn = int(re.search(TURN + r"(\d+)", json.dumps(messages[start].get("content"))).group(1))
    done = sum(1 for m in messages[start:] if m.get("role") == "tool")
    if done == 0:
        return {"name": "read_image", "arguments": json.dumps({"file_path": "spectra/B%d.png" % turn})}
    if done == 1:
        return {"name": "bash", "arguments": json.dumps(
            {"command": "ls spectra | wc -l; echo turn %d >> notes.txt; tail -n 1 notes.txt" % turn,
             "description": "note the image"})}
    return None


class Stub(http.server.BaseHTTPRequestHandler):
    requests = []
    agent_like = False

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
        if Stub.agent_like:
            call = agent_like_call(messages)
        elif len(tool_results) == 0:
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
    from multivac_rsi.runner.engines import DshHarness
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


def owner_and_mode(path):
    try:
        info = os.stat(path)
    except OSError as error:
        return {"error": errno.errorcode.get(error.errno, str(error.errno))}
    return {"uid": info.st_uid, "mode": oct(info.st_mode & 0o7777)}


def openable(directory):
    """Can this process still open every file below the DSH sessions folder?"""
    try:
        files = [p for p in Path(directory).rglob("*") if p.is_file()]
        for path in files:
            with path.open("rb"):
                pass
        return {"files": len(files), "ok": True}
    except OSError as error:
        return {"ok": False, "error": errno.errorcode.get(error.errno, str(error.errno))}


def run_agent_like(base, mount_root, port, turns=3, escalation_fields="disabled"):
    from multivac_rsi.runner.engines import DshHarness
    from multivac_rsi.runner.trace_evidence import AgentEvidenceSpec, export_native_trace
    workdir = base / "work"
    (workdir / "spectra").mkdir(parents=True)
    for turn in range(turns):
        (workdir / ("spectra/B%d.png" % turn)).write_bytes(png(64 + 16 * turn, 48))
    os.environ.update({"RSI_DSH_FILE_TOOLS": "shell_with_read", "RSI_MAX_TOKENS": "1024",
                       "RSI_DSH_ESCALATION_FIELDS": escalation_fields,
                       "DSH_PERMISSION_MODE": "danger-full-access", "RSI_DSH_WEB_TOOLS": "disabled",
                       "RSI_TURN_TIMEOUT_S": "300", "RSI_AGENT_TIMEOUT_S": "120"})
    Stub.requests, Stub.agent_like = [], True
    driver = {"kind": "local_serve", "base_url": "http://127.0.0.1:%d/v1" % port, "model": "probe-vision",
              "api_protocol": "chat_completions", "output_limit_parameter": "max_tokens", "image_input": True,
              "timeout_s": 120}
    profile = Path(mount_root) / "harness/dsh/profile"
    out = {"uid": os.getuid(), "escalation_fields": escalation_fields, "mount_root": owner_and_mode(mount_root), "profile_before": owner_and_mode(profile),
           "turns": []}
    session = "probe-agent-like"
    harness = DshHarness()
    harness.start(workdir=workdir, config={"agent_driver": driver, "mount_root": str(mount_root)})
    try:
        out["profile"] = str(harness._surface.paths.profile)
        for turn in range(turns):
            seen = len(Stub.requests)
            result = harness.run_turn("%s%d: look at spectra/B%d.png, then note it with bash." % (TURN, turn, turn),
                                      session_id=session)
            requests = Stub.requests[seen:]
            out["turns"].append({
                "turn": turn, "status": result.status, "error": (result.error or "")[:400],
                "requests": len(requests), "tools": requests[0]["tools"] if requests else None,
                "image_parts": sum(len(r["image_parts"]) for r in requests),
                "tool_results": [t[:160] for r in requests[-1:] for t in r["tool_results"][-2:]],
                "profile": owner_and_mode(profile), "store_home": owner_and_mode(profile / "multivac-rsi-attachments"),
                "sessions_openable": openable(profile / "sessions")})
    finally:
        harness.stop()
    try:
        receipt = export_native_trace(harness, session_id=session, destination=base / "native_trace.tar.gz",
                                      spec=AgentEvidenceSpec(native_trace="optional"))
        out["trace_export"] = {k: v for k, v in receipt.items() if isinstance(v, (bool, int, str)) and len(str(v)) < 200}
    except Exception as error:
        out["trace_export"] = {"ok": False, "error": "%s: %s" % (type(error).__name__, str(error)[:300])}
    out["notes"] = (workdir / "notes.txt").read_text().split("\n") if (workdir / "notes.txt").exists() else None
    out["profile_after"] = owner_and_mode(profile)
    return out


def main():
    out = Path(sys.argv[1]); modes = sys.argv[2:] or ["native", "shell", "shell_with_read"]
    agent_like = modes[0] == "--agent-like"
    out.mkdir(parents=True, exist_ok=False)
    os.environ["TMPDIR"] = str(out / "tmp"); (out / "tmp").mkdir()
    status = Path("/proc/self/status").read_text()
    receipt = {"kernel": platform.release(), "landlock_abi": landlock_abi(),
               "no_new_privs": next((l.split()[1] for l in status.splitlines() if l.startswith("NoNewPrivs")), None),
               "cap_eff": next((l.split()[1] for l in status.splitlines() if l.startswith("CapEff")), None),
               "uid": os.getuid(),
               "links": link_checks(out / "links")}
    import deepseek_harness, multivac_rsi
    from multivac_rsi.runner.engines import _dsh_runtime_version
    receipt["dsh_runtime"] = _dsh_runtime_version(); receipt["multivac_rsi_from"] = str(Path(multivac_rsi.__file__).parent)
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Stub)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    receipt["modes"] = []
    if agent_like:
        try:
            receipt["agent_like"] = run_agent_like(out / "agent-like", modes[1], server.server_address[1],
                                                   escalation_fields=(modes[2:] or ["disabled"])[0])
        except Exception as error:
            receipt["agent_like"] = {"exception": "%s: %s" % (type(error).__name__, str(error)[:600])}
        modes = []
    for mode in modes:
        try:
            receipt["modes"].append(run_mode(out / "modes", mode, server.server_address[1]))
        except Exception as error:  # recorded, the next mode still runs
            receipt["modes"].append({"mode": mode, "exception": "%s: %s" % (type(error).__name__, str(error)[:600])})
    server.shutdown()
    print("PROBE_RECEIPT " + json.dumps(receipt))


if __name__ == "__main__":
    main()
