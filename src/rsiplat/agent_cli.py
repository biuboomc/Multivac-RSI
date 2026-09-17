"""Unified platform CLI (design A): ``rsiplat lease …`` / ``python -m rsiplat.agent_cli``.

The model / harness talks *only* to this CLI. Host maps requests to backends
(mock-rjob / mock-sandbox / local / later real). Never exposes ``rjob`` or
``sandboxctl``.

Requires ``RSI_AGENT_GATE`` = Unix socket path of a running ``AgentGateServer``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

from rsiplat.agent_gate import AGENT_GATE_ENV, call_gate, gate_path_from_env

# Exit codes (honest, stable for scripts)
EXIT_OK = 0
EXIT_ERROR = 1
EXIT_REJECTED = 2
EXIT_BACKEND = 3
EXIT_USAGE = 64


def _print_json(obj: Any, *, stream=None) -> None:
    print(json.dumps(obj, ensure_ascii=False, indent=2), file=stream or sys.stdout)


def _emit_response(resp: Mapping[str, Any], *, raw: bool = False) -> int:
    if raw:
        _print_json(resp)
    if not resp.get("ok"):
        err = resp.get("error") or {}
        typ = err.get("type", "Error")
        msg = err.get("message", "unknown error")
        code = err.get("code")
        line = f"{typ}" + (f"[{code}]" if code else "") + f": {msg}"
        print(line, file=sys.stderr)
        if not raw:
            _print_json(resp, stream=sys.stderr)
        if typ == "LeaseRejected":
            return EXIT_REJECTED
        if typ == "BackendError":
            return EXIT_BACKEND
        return EXIT_ERROR
    if not raw:
        _print_json(resp.get("result"))
    return EXIT_OK


def _call(op: str, payload: dict[str, Any] | None = None, *, timeout_s: float = 120.0) -> dict[str, Any]:
    req = {"op": op, **(payload or {})}
    return call_gate(gate_path_from_env(), req, timeout_s=timeout_s)


def cmd_describe(_args: argparse.Namespace) -> int:
    return _emit_response(_call("describe"))


def cmd_lease_request(args: argparse.Namespace) -> int:
    payload: dict[str, Any] = {
        "role": args.role,
        "image": args.image,
        "timeout_s": args.timeout,
        "gpu": args.gpu,
        "cpu": args.cpu,
        "mem_gb": args.mem,
        "disk_gb": args.disk,
        "exclusive": not args.shared,
        "label": args.label or "",
    }
    if args.gpu_mem is not None:
        payload["gpu_mem_gb"] = args.gpu_mem
    resp = _call("lease.request", payload)
    if args.raw:
        return _emit_response(resp, raw=True)
    if not resp.get("ok"):
        return _emit_response(resp)
    # Default: print opaque lease id (also full JSON result is fine)
    result = resp.get("result") or {}
    if args.json:
        _print_json(result)
    else:
        print(result.get("id", ""))
    return EXIT_OK


def cmd_lease_wait(args: argparse.Namespace) -> int:
    resp = _call(
        "lease.wait",
        {"id": args.id, "until": args.until, "timeout_s": args.timeout},
        timeout_s=float(args.timeout) + 5.0,
    )
    return _emit_response(resp, raw=args.raw)


def cmd_lease_state(args: argparse.Namespace) -> int:
    return _emit_response(_call("lease.state", {"id": args.id}), raw=args.raw)


def cmd_lease_exec(args: argparse.Namespace) -> int:
    argv = list(args.argv)
    if not argv:
        print("lease exec requires argv after --", file=sys.stderr)
        return EXIT_USAGE
    resp = _call(
        "lease.exec",
        {"id": args.id, "argv": argv, "timeout_s": args.timeout},
        timeout_s=float(args.timeout) + 5.0,
    )
    if not resp.get("ok"):
        return _emit_response(resp, raw=args.raw)
    result = resp.get("result") or {}
    if args.raw or args.json:
        _print_json(result)
    else:
        sys.stdout.write(result.get("stdout") or "")
        if result.get("stderr"):
            sys.stderr.write(result.get("stderr") or "")
    # Propagate remote exit code when not timed out / infra error
    if result.get("timed_out"):
        return EXIT_ERROR
    code = int(result.get("exit_code", 1))
    return code if code != 0 else EXIT_OK


def cmd_lease_put(args: argparse.Namespace) -> int:
    src = str(Path(args.src).resolve())
    return _emit_response(
        _call("lease.put", {"id": args.id, "src": src, "dst": args.dst}),
        raw=args.raw,
    )


def cmd_lease_get(args: argparse.Namespace) -> int:
    payload: dict[str, Any] = {"id": args.id, "src": args.src}
    if args.out:
        payload["out"] = str(Path(args.out).resolve())
    return _emit_response(_call("lease.get", payload), raw=args.raw)


def cmd_lease_logs(args: argparse.Namespace) -> int:
    resp = _call("lease.logs", {"id": args.id})
    if not resp.get("ok"):
        return _emit_response(resp, raw=args.raw)
    result = resp.get("result") or {}
    if args.json or args.raw:
        _print_json(result if args.json else resp)
    else:
        for line in result.get("lines") or []:
            print(line)
    return EXIT_OK


def cmd_lease_release(args: argparse.Namespace) -> int:
    return _emit_response(_call("lease.release", {"id": args.id}), raw=args.raw)



def cmd_lease_entry(args: argparse.Namespace) -> int:
    """Print machine entry JSON for a READY lease (never includes keys)."""
    return _emit_response(
        _call("lease.entry", {"id": args.id}, timeout_s=30.0),
        raw=args.raw,
    )


def cmd_connect(args: argparse.Namespace) -> int:
    """Attach to a lease like SSH — via the Host gate proxy, never with raw keys.

    ``rsiplat connect <id>``            interactive shell (gate-mediated)
    ``rsiplat connect <id> -- <cmd…>``  one remote command via the same proxy
    """
    argv = list(getattr(args, "argv", []) or [])
    if argv:
        resp = _call(
            "lease.connect",
            {"id": args.id, "argv": argv, "timeout_s": args.timeout},
            timeout_s=float(args.timeout) + 5.0,
        )
        if not resp.get("ok"):
            return _emit_response(resp, raw=args.raw)
        result = resp.get("result") or {}
        if args.raw or args.json:
            _print_json(result)
        else:
            entry = result.get("entry")
            if entry and not getattr(args, "quiet_entry", False):
                print("# machine entry (no keys):", json.dumps(entry, ensure_ascii=False))
            sys.stdout.write(result.get("stdout") or "")
            if result.get("stderr"):
                sys.stderr.write(result.get("stderr") or "")
        if result.get("timed_out"):
            return EXIT_ERROR
        code = int(result.get("exit_code", 1))
        return code if code != 0 else EXIT_OK
    return _connect_interactive(args.id, raw=args.raw)


def _connect_interactive(lease_id: str, *, raw: bool = False) -> int:
    import os
    import select
    import socket

    path = str(gate_path_from_env())
    if not Path(path).exists():
        print(f"Error: agent gate socket not found: {path}", file=sys.stderr)
        return EXIT_ERROR
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        s.connect(path)
        req = {"op": "lease.connect", "id": lease_id, "mode": "shell"}
        s.sendall(json.dumps(req, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        # Duplex: do not shutdown write — shell needs stdin.
        buf = bytearray()
        nl = bytes([10])
        while nl not in buf:
            chunk = s.recv(65536)
            if not chunk:
                print("Error: empty response from agent gate", file=sys.stderr)
                return EXIT_ERROR
            buf.extend(chunk)
            if len(buf) > 16 << 20:
                print("Error: ack too large", file=sys.stderr)
                return EXIT_ERROR
        line, _, rest = buf.partition(nl)
        try:
            ack = json.loads(line.decode("utf-8"))
        except json.JSONDecodeError as e:
            print(f"Error: invalid connect ack: {e}", file=sys.stderr)
            return EXIT_ERROR
        if not ack.get("ok"):
            return _emit_response(ack, raw=raw)
        result = ack.get("result") or {}
        entry = result.get("entry")
        if entry and not raw:
            print("# connected (gate-mediated; no keys handed to agent)", file=sys.stderr)
            print("# entry:", json.dumps(entry, ensure_ascii=False), file=sys.stderr)
        if rest:
            sys.stdout.buffer.write(rest)
            sys.stdout.buffer.flush()
        stdin_fd = sys.stdin.fileno()
        try:
            while True:
                ready, _, _ = select.select([s, stdin_fd], [], [], 1.0)
                if s in ready:
                    data = s.recv(65536)
                    if not data:
                        break
                    sys.stdout.buffer.write(data)
                    sys.stdout.buffer.flush()
                if stdin_fd in ready:
                    data = os.read(stdin_fd, 65536)
                    if not data:
                        break
                    s.sendall(data)
        except KeyboardInterrupt:
            print("", file=sys.stderr)
            print("# disconnected", file=sys.stderr)
        return EXIT_OK
    except OSError as e:
        print(f"Error: {e}", file=sys.stderr)
        return EXIT_ERROR
    finally:
        try:
            s.close()
        except OSError:
            pass



def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="rsiplat",
        description=(
            "Unified RSI platform CLI (design A). Talks to Host agent gate via "
            f"{AGENT_GATE_ENV}. Never calls rjob/sandboxctl directly."
        ),
    )
    p.add_argument("--raw", action="store_true", help="print full {ok,result|error} envelope")
    sub = p.add_subparsers(dest="command", required=True)

    d = sub.add_parser("describe", help="dump CompatibilityView-ish JSON if Host registered it")
    d.set_defaults(func=cmd_describe)

    c = sub.add_parser(
        "connect",
        help="attach to a lease via Host gate (SSH-like; never returns keys): connect <id> [-- <cmd…>]",
    )
    c.add_argument("id")
    c.add_argument("--timeout", type=int, default=60, help="one-shot command timeout seconds")
    c.add_argument("--json", action="store_true", help="print one-shot result JSON")
    c.add_argument("--quiet-entry", action="store_true", help="do not print entry metadata line")
    c.set_defaults(func=cmd_connect, argv=[])

    lease = sub.add_parser("lease", help="compute lease lifecycle (mirrors ComputeClient)")
    lease_sub = lease.add_subparsers(dest="lease_cmd", required=True)

    req = lease_sub.add_parser("request", help="request a lease; prints opaque id")
    req.add_argument("--role", default="env", help="role (default: env)")
    req.add_argument("--image", default="local:agent", help="image ref (backend-interpreted)")
    req.add_argument("--gpu", type=int, default=0)
    req.add_argument("--gpu-mem", type=int, default=None, dest="gpu_mem")
    req.add_argument("--cpu", type=float, default=2.0)
    req.add_argument("--mem", type=int, default=8, help="memory GiB")
    req.add_argument("--disk", type=int, default=20, help="disk GiB")
    req.add_argument("--timeout", type=int, default=300, help="lease wall timeout seconds")
    req.add_argument("--label", default="")
    req.add_argument("--shared", action="store_true", help="exclusive=False")
    req.add_argument("--json", action="store_true", help="print JSON {id} instead of bare id")
    req.set_defaults(func=cmd_lease_request)

    w = lease_sub.add_parser("wait", help="wait until READY or DONE")
    w.add_argument("id")
    w.add_argument("--until", choices=("READY", "DONE"), default="READY")
    w.add_argument("--timeout", type=float, default=3600)
    w.set_defaults(func=cmd_lease_wait)

    st = lease_sub.add_parser("state", help="print lease state")
    st.add_argument("id")
    st.set_defaults(func=cmd_lease_state)

    ex = lease_sub.add_parser("exec", help="exec argv on lease: lease exec <id> [opts] -- <argv…>")
    ex.add_argument("--timeout", type=int, default=60)
    ex.add_argument("--json", action="store_true", help="print ExecResult JSON")
    ex.add_argument("id")
    # argv filled by main() after splitting on '--' (REMAINDER would swallow opts after id)
    ex.set_defaults(func=cmd_lease_exec, argv=[])

    put = lease_sub.add_parser("put", help="copy local file/dir into the unit")
    put.add_argument("id")
    put.add_argument("src")
    put.add_argument("dst")
    put.set_defaults(func=cmd_lease_put)

    get = lease_sub.add_parser("get", help="pull path from unit into artifact store / --out")
    get.add_argument("id")
    get.add_argument("src")
    get.add_argument("--out", default=None, help="optional host path to materialize the artifact")
    get.set_defaults(func=cmd_lease_get)

    logs = lease_sub.add_parser("logs", help="print lease logs")
    logs.add_argument("id")
    logs.add_argument("--json", action="store_true")
    logs.set_defaults(func=cmd_lease_logs)

    ent = lease_sub.add_parser("entry", help="print machine entry JSON (host/port/user/protocol; no keys)")
    ent.add_argument("id")
    ent.set_defaults(func=cmd_lease_entry)

    rel = lease_sub.add_parser("release", help="release lease; print receipt JSON")
    rel.add_argument("id")
    rel.set_defaults(func=cmd_lease_release)

    return p


def main(argv: Sequence[str] | None = None) -> int:
    argv_list = list(sys.argv[1:] if argv is None else argv)
    # `lease exec <id> -- cmd…` / `connect <id> -- cmd…`: split so opts parse; argv after --.
    exec_argv: list[str] | None = None
    connect_argv: list[str] | None = None
    if len(argv_list) >= 2 and argv_list[0] == "lease" and argv_list[1] == "exec" and "--" in argv_list:
        i = argv_list.index("--")
        argv_list, exec_argv = argv_list[:i], argv_list[i + 1 :]
    elif len(argv_list) >= 1 and argv_list[0] == "connect" and "--" in argv_list:
        i = argv_list.index("--")
        argv_list, connect_argv = argv_list[:i], argv_list[i + 1 :]

    p = build_parser()
    try:
        args = p.parse_args(argv_list)
    except SystemExit as e:
        code = e.code
        return int(code) if isinstance(code, int) else EXIT_USAGE

    if exec_argv is not None and getattr(args, "lease_cmd", None) == "exec":
        args.argv = exec_argv
    if connect_argv is not None and getattr(args, "command", None) == "connect":
        args.argv = connect_argv

    try:
        return int(args.func(args))
    except FileNotFoundError as e:
        print(f"Error: {e}", file=sys.stderr)
        return EXIT_ERROR
    except RuntimeError as e:
        print(f"Error: {e}", file=sys.stderr)
        return EXIT_ERROR


if __name__ == "__main__":
    raise SystemExit(main())


def rsiconnect_main(argv: Sequence[str] | None = None) -> int:
    """Console-script alias: ``rsiconnect <lease_id> [-- cmd…]`` → ``rsiplat connect …``."""
    args = list(sys.argv[1:] if argv is None else argv)
    return main(["connect", *args])
