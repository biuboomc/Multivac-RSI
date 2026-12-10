"""Unified platform CLI (design A): ``multivac-rsi lease …`` / ``python -m multivac_rsi.agent_cli``.

The model / harness talks *only* to this CLI. Host maps requests to backends
(plugin scheduler / sandbox / local / container). Never exposes backend CLIs directly.

Requires ``RSI_AGENT_GATE``: a Unix socket path, or ``tcp://host:port``.
TCP also requires ``RSI_AGENT_GATE_TOKEN``. Neither address nor token is baked into an image.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

from multivac_rsi.agent_gate import AGENT_GATE_ENV, call_gate, connect_gate, gate_endpoint_from_env
from multivac_rsi import legacy_identifiers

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
    _acknowledge_layer_messages(resp)
    return EXIT_OK


def _acknowledge_layer_messages(resp: Mapping[str, Any]) -> None:
    """Tell the Gate the layer messages on this reply were printed (``layer.ack``).

    Only this marks them delivered; a reply that never reached the screen
    leaves them pending, and they come again on the next reply.
    """
    result = resp.get("result")
    ids = (result.get("layer_message_ids") if isinstance(result, Mapping) else None) or resp.get("layer_message_ids")
    if not isinstance(ids, list) or not ids:
        return
    try:
        _call("layer.ack", {"ids": ids}, timeout_s=15.0)
    except Exception:  # noqa: BLE001 - unacknowledged stays pending, by design
        pass


def _call(op: str, payload: dict[str, Any] | None = None, *, timeout_s: float = 120.0) -> dict[str, Any]:
    req = {"op": op, **(payload or {})}
    return call_gate(gate_endpoint_from_env(), req, timeout_s=timeout_s)



def _scrub_probe_text(text: str) -> str:
    """Redact obvious key material before persisting probe stdout/stderr."""
    out = text or ""
    for bad in (
        "BEGIN OPENSSH PRIVATE KEY",
        "BEGIN RSA PRIVATE KEY",
        "BEGIN PRIVATE KEY",
        "BEGIN EC PRIVATE KEY",
    ):
        if bad in out:
            out = out.replace(bad, "[REDACTED-KEY-HEADER]")
    return out


def _record_last_connect(
    lease_id: str,
    *,
    op: str = "lease.connect",
    ok: bool = True,
    extra: Mapping[str, Any] | None = None,
) -> Path | None:
    """Best-effort agent-visible audit under ``.rsi/last_connect.json``.

    Marks ``initiated_from=model-via-multivac-rsi-cli`` so Host can distinguish
    CLI-driven (model-initiated) connects from Host ConnectCli.
    Never writes secrets. Persist connect probe ``stdout_tail`` so Host harvest
    can verify real-worker fingerprints (HOSTNAME= / NO_GPFS=).
    """
    import os
    from datetime import datetime, timezone

    workdir = Path(os.environ.get("RSI_WORKDIR") or os.getcwd())
    cwd = Path(os.getcwd())
    roots = [workdir]
    if cwd.resolve() != workdir.resolve():
        roots.append(cwd)
    payload: dict[str, Any] = {
        "execute_mode": "harness",
        "initiated_from": "model-via-multivac-rsi-cli",
        "op": op,
        "lease_id": lease_id,
        "ok": ok,
        "heval_requested": False,
        "ts": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "rsi_workdir": str(workdir),
        "cwd": str(cwd),
    }
    if extra:
        payload.update(dict(extra))
    body = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    primary: Path | None = None
    for root in roots:
        rsi = root / ".rsi"
        try:
            rsi.mkdir(parents=True, exist_ok=True)
            dest = rsi / "last_connect.json"
            dest.write_text(body, encoding="utf-8")
            if primary is None:
                primary = dest
        except OSError:
            continue
    return primary


def cmd_describe(_args: argparse.Namespace) -> int:
    return _emit_response(_call("describe"))


def cmd_eval_task_view(args: argparse.Namespace) -> int:
    return _emit_response(
        _call("eval.task_view", {}, timeout_s=float(args.timeout)),
        raw=args.raw,
    )


def cmd_eval_submit_attempt(args: argparse.Namespace) -> int:
    payload: dict[str, Any] = {
        "kind": args.kind,
        "path": args.path,
        "rationale": args.rationale or "",
        "changed_surface": args.changed_surface or "",
    }
    if args.attempt_id:
        payload["attempt_id"] = args.attempt_id
    if getattr(args, "asynchronous", False):
        payload["async"] = True
    if getattr(args, "parent", None):
        payload["parent_attempt_ids"] = list(args.parent)
    if getattr(args, "branch_path", None):
        payload["branch_path"] = args.branch_path
    return _emit_response(
        _call("eval.submit_attempt", payload, timeout_s=float(args.timeout)),
        raw=args.raw,
    )


def cmd_eval_submit_reference(args: argparse.Namespace) -> int:
    payload = {"reference_id": args.reference_id}
    if args.retry_failed:
        payload["retry_failed"] = True
    return _emit_response(
        _call("eval.submit_reference", payload, timeout_s=float(args.timeout)),
        raw=args.raw,
    )


def cmd_eval_last_result(args: argparse.Namespace) -> int:
    return _emit_response(
        _call("eval.last_result", {}, timeout_s=float(args.timeout)),
        raw=args.raw,
    )


def cmd_eval_lifecycle(args: argparse.Namespace) -> int:
    payload: dict[str, Any] = {}
    if getattr(args, "attempt_id", None):
        payload["attempt_id"] = args.attempt_id
    timeout = float(args.timeout)
    if args.eval_cmd in {"wait", "status"}:
        # ``status`` too: the gate may hold it while nothing can change, and
        # holds it no longer than this client waits (idle design rev 6.1).
        payload["timeout_s"] = timeout
    op = {"attempt-status": "eval.attempt_status", "wait": "eval.wait", "cancel": "eval.cancel", "status": "eval.status"}[args.eval_cmd]
    return _emit_response(_call(op, payload, timeout_s=timeout + 5), raw=args.raw)


def cmd_task_action(args: argparse.Namespace) -> int:
    payload = {}
    if args.action_cmd == "submit":
        payload = {"path": args.path}
        if args.request_id:
            payload["request_id"] = args.request_id
    elif args.action_cmd != "list":
        payload = {"method_id": args.method_id}
    if args.action_cmd == "wait":
        payload["timeout_s"] = args.timeout
    request = {} if args.action_cmd == "list" else {"action": args.action, "payload": payload}
    return _emit_response(_call("action." + args.action_cmd, request,
                               timeout_s=float(args.timeout) + 5), raw=args.raw)


def cmd_training(args):
    payload={}
    if args.train_cmd=='submit':
        payload={'path':args.path}
        if args.request_id:payload['request_id']=args.request_id
    elif args.train_cmd in {'status','wait','cancel','abandon'}:payload={'job_id':args.job_id}
    if args.train_cmd=='wait':payload['timeout_s']=args.timeout
    if args.train_cmd=='evaluate':payload={'job_id':args.job_id,'attempt_id':args.attempt_id,
        'rationale':args.rationale,'changed_surface':args.changed_surface}
    return _emit_response(_call(getattr(args,'operation_namespace','train')+'.'+args.train_cmd,payload,timeout_s=float(args.timeout)+5),raw=args.raw)


def cmd_eval_candidates(args: argparse.Namespace) -> int:
    payload: dict[str, Any] = {}
    if args.limit is not None:
        payload["limit"] = int(args.limit)
    if args.offset:
        payload["offset"] = int(args.offset)
    return _emit_response(_call("eval.candidates", payload, timeout_s=float(args.timeout)), raw=args.raw)


def cmd_eval_checkout(args: argparse.Namespace) -> int:
    payload: dict[str, Any] = {
        "attempt_id": args.attempt,
        "dest": args.dest,
        "overwrite": bool(args.overwrite),
    }
    return _emit_response(_call("eval.checkout", payload, timeout_s=float(args.timeout)), raw=args.raw)


def cmd_eval_replicate(args: argparse.Namespace) -> int:
    payload: dict[str, Any] = {"attempt_id": args.attempt}
    return _emit_response(_call("eval.replicate", payload, timeout_s=float(args.timeout)), raw=args.raw)


def cmd_verify(args: argparse.Namespace) -> int:
    subcmd = args.verify_cmd
    payload: dict[str, Any] = {}
    if subcmd == "register":
        payload["code_path"] = args.code
        if args.items:
            payload["items_path"] = args.items
        if args.gpu:
            payload["gpu"] = int(args.gpu)
        if args.image:
            payload["image"] = args.image
        payload["timeout_s"] = int(args.timeout)
    elif subcmd == "run":
        payload["verifier_id"] = args.verifier_id
        payload["candidate_path"] = args.candidate
        if args.candidate_id:
            payload["candidate_id"] = args.candidate_id
    return _emit_response(_call(f"verify.{subcmd}", payload, timeout_s=float(args.call_timeout)), raw=args.raw)


def cmd_mem(args: argparse.Namespace) -> int:
    subcmd = args.mem_cmd
    payload: dict[str, Any] = {}
    if subcmd == "list":
        if args.scope:
            payload["scope_type"] = args.scope
        if args.scope_id is not None:
            payload["scope_id"] = args.scope_id
        if args.kind:
            payload["kind"] = args.kind
        if args.include_superseded:
            payload["include_superseded"] = True
        if args.pinned_only:
            payload["pinned_only"] = True
        payload["limit"] = int(args.limit)
        if args.max_bytes is not None:
            payload["max_bytes"] = int(args.max_bytes)
    elif subcmd == "read":
        payload["id"] = args.id
        if args.max_bytes is not None:
            payload["max_bytes"] = int(args.max_bytes)
    elif subcmd == "upsert":
        payload["content"] = args.content
        if args.id:
            payload["id"] = args.id
        if args.scope:
            payload["scope_type"] = args.scope
        if args.scope_id is not None:
            payload["scope_id"] = args.scope_id
        if args.kind:
            payload["kind"] = args.kind
        if args.title:
            payload["title"] = args.title
        if args.pinned:
            payload["pinned"] = True
        if args.evidence_ref:
            payload["evidence_refs"] = list(args.evidence_ref)
        if args.expected_version is not None:
            payload["expected_version"] = int(args.expected_version)
    elif subcmd == "supersede":
        payload["id"] = args.id
        if args.new_id:
            payload["new_id"] = args.new_id
        if args.reason:
            payload["reason"] = args.reason
    elif subcmd == "promote":
        payload["id"] = args.id
        payload["to_scope_type"] = args.to_scope
        if args.to_scope_id is not None:
            payload["to_scope_id"] = args.to_scope_id
        if args.evidence_ref:
            payload["evidence_refs"] = list(args.evidence_ref)
    elif subcmd == "core":
        if args.branch_path is not None:
            payload["branch_path"] = args.branch_path
        if args.max_bytes is not None:
            payload["max_bytes"] = int(args.max_bytes)
    return _emit_response(_call(f"mem.{subcmd}", payload, timeout_s=float(args.timeout)), raw=args.raw)


def cmd_eval_request_final(args: argparse.Namespace) -> int:
    payload: dict[str, Any] = ({"reference_id": args.reference_id} if args.reference_id is not None
                               else {"attempt_id": args.attempt_id})
    return _emit_response(
        _call("eval.request_final", payload, timeout_s=float(args.timeout)),
        raw=args.raw,
    )


def lease_timeout_s(role: str, timeout: int | None) -> int:
    """Seconds the lease may stay up after READY.

    ``--timeout`` is always honored. Train without that flag is 7200s: the
    old 300s default expired while the model was still writing the next
    command, and ``lease wait`` then saw TIMEOUT.
    """
    if timeout is not None:
        return int(timeout)
    if str(role) == "train":
        return 7200
    return 300


def cmd_lease_request(args: argparse.Namespace) -> int:
    payload: dict[str, Any] = {
        "role": args.role,
        "timeout_s": lease_timeout_s(args.role, args.timeout),
        "gpu": args.gpu,
        "cpu": args.cpu,
        "mem_gb": args.mem,
        "disk_gb": args.disk,
        "exclusive": not args.shared,
        "label": args.label or "",
    }
    if args.image is not None:
        payload['image'] = args.image
    if args.gpu_mem is not None:
        payload["gpu_mem_gb"] = args.gpu_mem
    # Submit plus one status get. Must outlive those RPCs or the id is dropped.
    resp = _call("lease.request", payload, timeout_s=200.0)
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
    """Attach to a lease via the Host gate proxy (never raw keys).

    ``multivac-rsi connect <id>``            interactive Session REPL (unit-isolated)
    ``multivac-rsi connect <id> -- <cmd…>``  one-shot shortcut via the same proxy

    Interactive is **not** Host ``bash -i``: commands run through
    ``Session`` / ``open_channel`` with role denylist. Requires ``allow_session``.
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
        stdout = _scrub_probe_text(str(result.get("stdout") or ""))
        stderr = _scrub_probe_text(str(result.get("stderr") or ""))
        # Cap tails: enough for hostname/NO_GPFS/PWD probes; avoid dumping huge logs.
        stdout_tail = stdout[-2000:]
        stderr_tail = stderr[-500:] if stderr else ""
        if result.get("timed_out"):
            _record_last_connect(
                args.id,
                ok=False,
                extra={
                    "timed_out": True,
                    "has_argv": True,
                    "stdout_tail": stdout_tail,
                    "stderr_tail": stderr_tail,
                },
            )
            return EXIT_ERROR
        code = int(result.get("exit_code", 1))
        _record_last_connect(
            args.id,
            ok=(code == 0),
            extra={
                "exit_code": code,
                "has_argv": True,
                "stdout_tail": stdout_tail,
                "stderr_tail": stderr_tail,
                "stdout": stdout_tail,
            },
        )
        return code if code != 0 else EXIT_OK
    return _connect_interactive(
        args.id, raw=args.raw, timeout_s=int(getattr(args, "timeout", 3600) or 3600)
    )


def _connect_interactive(lease_id: str, *, raw: bool = False, timeout_s: int = 3600) -> int:
    """Session-mediated interactive REPL over the agent gate (not Host bash -i)."""
    try:
        endpoint = gate_endpoint_from_env()
        req = {
            "op": "lease.connect",
            "id": lease_id,
            "mode": "shell",
            "timeout_s": timeout_s,
        }
        s = connect_gate(endpoint, float(timeout_s), payload=req)
    except (FileNotFoundError, RuntimeError, OSError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return EXIT_ERROR
    try:
        s.sendall(json.dumps(req, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        buf = bytearray()
        while b"\n" not in buf:
            chunk = s.recv(65536)
            if not chunk:
                print("Error: empty response from agent gate", file=sys.stderr)
                return EXIT_ERROR
            buf.extend(chunk)
            if len(buf) > 16 << 20:
                print("Error: ack too large", file=sys.stderr)
                return EXIT_ERROR
        line, _, rest = buf.partition(b"\n")
        try:
            ack = json.loads(line.decode("utf-8"))
        except json.JSONDecodeError as e:
            print(f"Error: invalid connect ack: {e}", file=sys.stderr)
            return EXIT_ERROR
        if not ack.get("ok"):
            return _emit_response(ack, raw=raw)
        result = ack.get("result") or {}
        if result.get("isolation") != "session":
            print(
                "Error: interactive connect did not open a session channel "
                f"(got isolation={result.get('isolation')!r}); refusing Host-shell fallback",
                file=sys.stderr,
            )
            return EXIT_ERROR
        entry = result.get("entry")
        if not raw:
            print(
                "# connected (session-mediated; unit-isolated; no keys to agent)",
                file=sys.stderr,
            )
            if entry:
                print("# entry:", json.dumps(entry, ensure_ascii=False), file=sys.stderr)
            print("# type commands; 'exit' to quit (denylist enforced)", file=sys.stderr)
        leftover = bytearray(rest)
        last_code = EXIT_OK
        while True:
            try:
                line_in = sys.stdin.readline()
            except KeyboardInterrupt:
                print("", file=sys.stderr)
                print("# disconnected", file=sys.stderr)
                break
            if line_in == "":
                break
            cmd = line_in.rstrip("\n\r")
            s.sendall((cmd + "\n").encode("utf-8"))
            while b"\n" not in leftover:
                chunk = s.recv(65536)
                if not chunk:
                    return last_code if last_code != 0 else EXIT_OK
                leftover.extend(chunk)
            resp_line, _, leftover = leftover.partition(b"\n")
            try:
                body = json.loads(resp_line.decode("utf-8"))
            except json.JSONDecodeError as e:
                print(f"Error: invalid session reply: {e}", file=sys.stderr)
                return EXIT_ERROR
            if raw:
                _print_json(body)
            else:
                sys.stdout.write(body.get("stdout") or "")
                err = body.get("stderr") or body.get("error") or ""
                if err:
                    sys.stderr.write(err if err.endswith("\n") else err + "\n")
            if body.get("eof"):
                break
            if body.get("denied"):
                last_code = 126
            elif body.get("timed_out"):
                last_code = EXIT_ERROR
            else:
                code = int(body.get("exit_code", 0) or 0)
                last_code = EXIT_OK if code == 0 else code
        return last_code if last_code != 0 else EXIT_OK
    except OSError as e:
        print(f"Error: {e}", file=sys.stderr)
        return EXIT_ERROR
    finally:
        try:
            s.close()
        except OSError:
            pass



def _ssh_dir(lease_id: str) -> Path:
    base = Path(os.environ.get("MULTIVAC_RSI_SSH_DIR") or Path.home() / ".multivac-rsi" / "ssh")
    if not lease_id or "/" in lease_id or lease_id.startswith("."):
        raise ValueError("invalid lease id")
    path = base / lease_id
    path.mkdir(parents=True, exist_ok=True)
    os.chmod(path, 0o700)
    return path


def ssh_setup(lease_id: str, *, regrant: bool = False) -> Path:
    """Create this lease's key pair (private key stays here), get a grant, write an ssh config.

    Returns the config path; ``ssh -F <config> rsi-<lease_id>`` then works for ssh, scp,
    sftp and rsync. Bytes travel through the Host gate (``ssh-proxy``).
    """
    return _ssh_config(lease_id, f"rsi-{lease_id}", lambda public: _call(
        "lease.ssh_grant", {"id": lease_id, "public_key": public}),
        lambda grant: ["ssh-proxy", lease_id, grant["grant_id"]], regrant=regrant)


def _ssh_config(name: str, alias: str, grant_request, proxy_args, *, regrant: bool) -> Path:
    import shlex
    import subprocess

    folder = _ssh_dir(name)
    key = folder / "id_ed25519"
    if not key.exists():
        subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", f"multivac-rsi-{name}", "-f", str(key)],
                       check=True, stdin=subprocess.DEVNULL)
    grant_file = folder / "grant.json"
    grant = None
    if grant_file.exists() and not regrant:
        grant = json.loads(grant_file.read_text(encoding="utf-8"))
    if grant is None:
        public = (folder / "id_ed25519.pub").read_text(encoding="utf-8").strip()
        resp = grant_request(public)
        if not resp.get("ok"):
            err = resp.get("error") or {}
            raise RuntimeError(f"ssh grant refused: {err.get('type')}[{err.get('code')}]: {err.get('message')}")
        grant = resp["result"]
        grant_file.write_text(json.dumps(grant), encoding="utf-8")
    proxy = " ".join(shlex.quote(part) for part in
                     [sys.executable, "-m", "multivac_rsi.agent_cli", *proxy_args(grant)])
    config = folder / "config"
    config.write_text("\n".join([
        f"Host {alias}",
        f"  User {grant.get('user') or 'root'}",
        "  HostName unit",
        f"  IdentityFile {key}",
        "  IdentitiesOnly yes",
        f"  ProxyCommand {proxy}",
        f"  UserKnownHostsFile {folder / 'known_hosts'}",
        "  StrictHostKeyChecking accept-new",
        "  ServerAliveInterval 30",
        "",
    ]), encoding="utf-8")
    return config


def cmd_ssh(args: argparse.Namespace) -> int:
    try:
        config = ssh_setup(args.id, regrant=args.regrant)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return EXIT_REJECTED if "refused" in str(exc) else EXIT_ERROR
    if args.setup_only:
        print(config)
        return EXIT_OK
    argv = ["ssh", "-F", str(config), f"rsi-{args.id}", *args.argv]
    sys.stdout.flush()
    os.execvp("ssh", argv)
    return EXIT_ERROR  # unreachable


def layer_ssh_setup(lease: str, *, regrant: bool = False) -> Path:
    """``ssh_setup`` for a unit of the layer below this one; alias ``rsi-lower-<lease>``."""
    return _ssh_config(f"lower--{lease}", f"rsi-lower-{lease}", lambda public: _call(
        "layer.ssh_grant", {"lease": lease, "public_key": public}),
        lambda grant: ["layer-ssh-proxy", lease, grant["grant_id"]], regrant=regrant)


def cmd_layer_ssh(args: argparse.Namespace) -> int:
    try:
        config = layer_ssh_setup(args.lease, regrant=args.regrant)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return EXIT_REJECTED if "refused" in str(exc) else EXIT_ERROR
    if args.setup_only:
        print(config)
        return EXIT_OK
    sys.stdout.flush()
    os.execvp("ssh", ["ssh", "-F", str(config), f"rsi-lower-{args.lease}", *getattr(args, "argv", [])])
    return EXIT_ERROR  # unreachable


def cmd_layer_ssh_proxy(args: argparse.Namespace) -> int:
    return _ssh_proxy({"op": "layer.ssh_tunnel", "lease": args.lease, "grant_id": args.grant_id},
                      f"multivac-rsi layer ssh {args.lease} --regrant")


def _inventory_path() -> Path:
    """``.rsi/inventory.json`` of the Agent's own workspace."""
    roots = [root for root in (os.environ.get("RSI_WORKDIR"), os.getcwd()) if root]
    candidates = [Path(root) / ".rsi" / "inventory.json" for root in roots or ["."]]
    return next((path for path in candidates if path.is_file()), candidates[0])


def _layer_loop(args: argparse.Namespace) -> dict[str, Any]:
    """The structure ``layer commit-loop`` hands down: a file, or an inventory entry.

    Read here rather than passed on as a path, because ``layer.commit_loop``
    takes the parsed object: the Host checks it with the same two calls a
    launch checks a declared loop with, and a path would have to resolve in the
    Host's filesystem rather than in the Agent's workspace.
    """
    # Exactly one of the two is set: argparse requires one of a mutually
    # exclusive pair, so "--loop was not given" is the inventory form -- and an
    # empty key then reaches the inventory and is told it is not in it, rather
    # than falling through to a path that is not there.
    if args.loop is None:
        key, path = args.loop_from_inventory, _inventory_path()
        try:
            inventory = json.loads(path.read_text(encoding="utf-8"))
        except OSError as error:
            raise RuntimeError(f"no inventory to take a loop from: {error}") from None
        except ValueError as error:
            raise RuntimeError(f"{path} is not readable JSON: {error}") from None
        if not isinstance(inventory, dict) or key not in inventory:
            held = ", ".join(sorted(inventory)) if isinstance(inventory, dict) and inventory else "(nothing)"
            raise RuntimeError(f"{path} has no {key!r}; it holds: {held}")
        loop, where = inventory[key], f"{path} [{key}]"
    else:
        source = Path(args.loop)
        try:
            loop = json.loads(source.read_text(encoding="utf-8"))
        except OSError as error:
            raise RuntimeError(f"cannot read the loop to hand down: {error}") from None
        except ValueError as error:
            raise RuntimeError(f"{source} is not readable JSON: {error}") from None
        where = str(source)
    if not isinstance(loop, dict):
        raise RuntimeError(f"{where} is not a loop structure: that is a JSON object of schema_version and "
                           "positions, declaring all six positions of one cycle")
    return loop


def _layer_patch(args: argparse.Namespace) -> dict[str, Any]:
    """The patch ``layer commit-patch`` hands down: a file or an inventory entry.

    Read in the Agent's own workspace, like ``commit-loop``'s structure, and
    sent as the object. ``--base-version`` fills or overrides ``base_version``,
    so a ready patch in the inventory can be written against whatever digest
    the brief or ``multivac-rsi layer status`` shows right now.
    """
    if args.patch is None:
        key, path = args.patch_from_inventory, _inventory_path()
        try:
            inventory = json.loads(path.read_text(encoding="utf-8"))
        except OSError as error:
            raise RuntimeError(f"no inventory to take a patch from: {error}") from None
        except ValueError as error:
            raise RuntimeError(f"{path} is not readable JSON: {error}") from None
        if not isinstance(inventory, dict) or key not in inventory:
            held = ", ".join(sorted(inventory)) if isinstance(inventory, dict) and inventory else "(nothing)"
            raise RuntimeError(f"{path} has no {key!r}; it holds: {held}")
        patch, where = inventory[key], f"{path} [{key}]"
    else:
        source = Path(args.patch)
        try:
            patch = json.loads(source.read_text(encoding="utf-8"))
        except OSError as error:
            raise RuntimeError(f"cannot read the patch: {error}") from None
        except ValueError as error:
            raise RuntimeError(f"{source} is not readable JSON: {error}") from None
        where = str(source)
    if not isinstance(patch, dict):
        raise RuntimeError(f"{where} is not a loop patch: that is a JSON object of schema_version "
                           "multivac_rsi.loop_patch.v1, base_version and ops")
    patch = dict(patch)
    if args.base_version:
        patch["base_version"] = args.base_version
    patch.setdefault("schema_version", "multivac_rsi.loop_patch.v1")
    return patch


def cmd_run_patch_loop(args: argparse.Namespace) -> int:
    """``multivac-rsi run patch-loop``: the operator's way to edit a running loop.

    Purely local: it reads the run's structure chain and writes one file into
    ``loop/patches/inbox``, which the run's controller applies at its next round
    boundary and journals as ``loop_structure_patched`` (author ``operator``) or
    ``loop_patch_refused``. The patch is checked here against the current
    version first, so a stale or malformed one is refused before it is queued;
    the controller checks it again when it applies it, because the structure
    may have moved in between.
    """
    from multivac_rsi.loop_patch import (LoopPatchError, PluginAllowlist, StructureChain, apply_patch,
                                    check_committed, queue_operator_patch)
    from multivac_rsi.op_definitions import OpDefStore, definer

    try:
        legacy_identifiers.refuse_run_from_before_rename(args.run_dir, "queue a loop patch for that run")
    except legacy_identifiers.RunPredatesRename as error:
        print(json.dumps({"ok": False, "error": str(error)}))
        return EXIT_ERROR
    loop_dir = Path(args.run_dir) / "loop"
    chain = StructureChain(loop_dir / "structures")
    current = chain.current()
    if current is None:
        print(json.dumps({"ok": False, "error": f"{loop_dir}/structures records no structure; this run "
                                                "walks no configured loop (yet)"}))
        return EXIT_ERROR
    try:
        patch = json.loads(Path(args.patch).read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        print(json.dumps({"ok": False, "error": f"cannot read the patch: {error}"}))
        return EXIT_ERROR
    if not isinstance(patch, dict):
        print(json.dumps({"ok": False, "error": "a loop patch is a JSON object"}))
        return EXIT_ERROR
    if args.base_version:
        patch["base_version"] = args.base_version
    patch.setdefault("schema_version", "multivac_rsi.loop_patch.v1")
    try:
        if patch.get("base_version") != current["digest"]:
            raise LoopPatchError(f"written against {patch.get('base_version')}, and the run walks "
                                 f"{current['version']} ({current['digest']})", code="conflict")
        from multivac_rsi.loop_patch import STACK_OPS, read_patch
        kinds = {op["op"] for op in read_patch(patch)["ops"]}
        if kinds & STACK_OPS:
            # An edit of the stack is checked against the live tree (height,
            # authority, ownership) by the run itself, at its next boundary.
            from multivac_rsi.loop_operations.stack import is_stack
            if kinds - STACK_OPS:
                raise LoopPatchError("a patch edits the stack or a cycle, not both")
            if not is_stack(chain.structure(current["version"])):
                raise LoopPatchError("this run is not a layer of a stack, so it has no stack to edit",
                                     code="not_allowed")
            queued = queue_operator_patch(loop_dir, patch, note=args.message, author="operator")
            print(json.dumps({"ok": True, "queued": str(queued), "base_version": current["digest"],
                              "base": current["version"], "ops": sorted(kinds),
                              "applies": "at the run's next round boundary, against the live stack"}))
            return 0
        store = OpDefStore(loop_dir / "opdefs")
        result = apply_patch(chain.structure(current["version"]), patch, define=definer(store))
        known = dict(result.definitions)
        from multivac_rsi.loop_operations.stack import check_stack_patch, is_stack
        if is_stack(chain.structure(current["version"])):
            # A layer run's own cycle: only what a layer structure takes, and
            # never through check_committed, which refuses layer operations in
            # a structure a lower run would walk.
            check_stack_patch(chain.structure(current["version"]), patch, result.structure)
            queued = queue_operator_patch(loop_dir, patch, note=args.message, author="operator")
            print(json.dumps({"ok": True, "queued": str(queued), "base_version": current["digest"],
                              "base": current["version"], "ops": result.ops,
                              "applies": "at the layer's next round boundary"}))
            return 0
        # The allow-list the controller applies is the launch structure's, so
        # the same refusal is given here before anything is queued. Resolving
        # needs the run's package, which only the controller has.
        check_committed(result.structure, resolve=False,
                        allowed=PluginAllowlist.for_launch(chain.structure(chain.records()[0]["version"])),
                        definitions=lambda ref: known[ref] if ref in known else store.get(ref))
    except LoopPatchError as error:
        print(json.dumps({"ok": False, "code": error.code, "op_index": error.op_index,
                          "error": error.describe(), "current_version": current["version"],
                          "current_digest": current["digest"]}))
        return EXIT_ERROR
    queued = queue_operator_patch(loop_dir, patch, note=args.message, author="operator")
    print(json.dumps({"ok": True, "queued": str(queued), "base_version": current["digest"],
                      "base": current["version"], "ops": result.ops,
                      "applies": "at the run's next round boundary"}))
    return 0


def cmd_layer(args: argparse.Namespace) -> int:
    op = args.layer_cmd
    payload: dict[str, Any] = {}
    if getattr(args, "layer", None) is not None:
        payload["layer"] = args.layer
    if op == "trajectory":
        payload.update(after=args.after, limit=args.limit)
    elif op == "trace":
        payload.update(offset=args.offset, limit=args.limit, max_chars=args.max_chars, raw=args.raw_lines)
    elif op in {"files", "read"}:
        payload["path"] = args.path
        if op == "read":
            payload.update(offset=args.offset, limit=args.limit)
    elif op == "diff":
        payload.update(round_a=args.round_a, round_b=args.round_b, stat=bool(args.stat),
                       max_chars=args.max_chars)
    elif op in {"commit", "commit-loop", "commit-patch", "pass", "continue", "revert"}:
        payload["message"] = args.message
        if op == "revert":
            payload["version"] = args.version
        if op == "commit-loop":
            payload["loop"] = _layer_loop(args)
        if op == "commit-patch":
            payload["patch"] = _layer_patch(args)
        if op == "commit" and getattr(args, "reset_session", False):
            payload["reset_session"] = True
    # A subcommand is spelled with a hyphen and the gate operation it reaches
    # with an underscore (``layer_link.LayerAction.OPERATIONS``); that is the
    # only place the two names differ.
    return _emit_response(_call("layer." + op.replace("-", "_"), payload, timeout_s=float(args.timeout)),
                          raw=args.raw)


def _channel_patch(args: argparse.Namespace) -> dict[str, Any]:
    """The define_channel patch ``observation define`` sends: a whole patch, or one channel wrapped in one."""
    source = Path(args.patch or args.channel)
    try:
        value = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise RuntimeError(f"cannot read {source}: {error}") from None
    if not isinstance(value, dict):
        raise RuntimeError(f"{source} is not a JSON object")
    if args.channel:
        value = {"ops": [{"op": "define_channel", "channel": value}]}
    patch = dict(value)
    patch.setdefault("schema_version", "multivac_rsi.loop_patch.v1")
    if args.base_version:
        patch["base_version"] = args.base_version
    elif "base_version" not in patch:
        # The plan this Agent sees now; a patch from the layer above in between
        # makes this one a conflict, which is said and changes nothing.
        status = _call("observation.status", {}, timeout_s=float(args.timeout))
        if not status.get("ok"):
            return {"error": status}
        patch["base_version"] = (status.get("result") or {}).get("digest")
    return patch


def _workspace_root() -> Path:
    return Path(os.environ.get("RSI_WORKDIR") or os.getcwd())


def cmd_workspace(args: argparse.Namespace) -> int:
    from multivac_rsi import workspace_snapshots

    ws = _workspace_root()
    cmd = args.workspace_cmd
    try:
        if cmd == "snapshot":
            result = workspace_snapshots.create_snapshot(
                ws,
                args.name,
                force=bool(args.force),
                note=str(args.note or ""),
            )
        elif cmd == "list":
            result = workspace_snapshots.list_snapshots(ws)
        elif cmd == "checkout":
            result = workspace_snapshots.checkout_snapshot(ws, args.name)
        elif cmd == "delete":
            result = workspace_snapshots.delete_snapshot(ws, args.name)
        else:
            return _emit_response(
                {"ok": False, "error": {"type": "ValueError", "message": f"unknown workspace command: {cmd}"}},
                raw=args.raw,
            )
    except (ValueError, FileNotFoundError, FileExistsError, PermissionError, OSError) as error:
        return _emit_response(
            {"ok": False, "error": {"type": type(error).__name__, "message": str(error)}},
            raw=args.raw,
        )
    return _emit_response({"ok": True, "result": result}, raw=args.raw)


def cmd_observation(args: argparse.Namespace) -> int:
    if args.observation_cmd == "status":
        return _emit_response(_call("observation.status", {}, timeout_s=float(args.timeout)), raw=args.raw)
    patch = _channel_patch(args)
    if "error" in patch:
        return _emit_response(patch["error"], raw=args.raw)
    return _emit_response(_call("observation.patch", {"patch": patch, "message": args.message},
                                timeout_s=float(args.timeout)), raw=args.raw)


def cmd_ssh_proxy(args: argparse.Namespace) -> int:
    """ProxyCommand: stdin/stdout <-> Host gate tunnel to the unit's sshd."""
    return _ssh_proxy({"op": "lease.ssh_tunnel", "id": args.id, "grant_id": args.grant_id},
                      f"multivac-rsi ssh {args.id} --regrant")


def _ssh_proxy(req: dict, regrant_hint: str) -> int:
    import socket
    import threading

    conn = connect_gate(gate_endpoint_from_env(), 30.0, payload=req)
    # Newline-terminated: the worker Gate relay forwards the first line only.
    conn.sendall(json.dumps(req, separators=(",", ":")).encode("utf-8") + b"\n")
    buf = bytearray()
    while b"\n" not in buf:
        chunk = conn.recv(65536)
        if not chunk or len(buf) > 1 << 20:
            print("Error: no ssh tunnel ack from agent gate", file=sys.stderr)
            return EXIT_ERROR
        buf.extend(chunk)
    line, _, rest = bytes(buf).partition(b"\n")
    ack = json.loads(line.decode("utf-8"))
    if not ack.get("ok"):
        err = ack.get("error") or {}
        print(f"Error: ssh tunnel refused: {err.get('message')} (run `{regrant_hint}`)", file=sys.stderr)
        return EXIT_REJECTED
    conn.settimeout(None)
    out = sys.stdout.buffer
    if rest:
        out.write(rest)
        out.flush()

    def upstream() -> None:
        source = sys.stdin.buffer
        try:
            while True:
                data = source.read1(65536) if hasattr(source, "read1") else source.read(65536)
                if not data:
                    conn.shutdown(socket.SHUT_WR)
                    return
                conn.sendall(data)
        except OSError:
            return

    threading.Thread(target=upstream, daemon=True).start()
    while True:
        data = conn.recv(65536)
        if not data:
            break
        out.write(data)
        out.flush()
    return EXIT_OK


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="multivac-rsi",
        description=(
            "Unified RSI platform CLI (design A). Talks to Host agent gate via "
            f"{AGENT_GATE_ENV}. Never calls backend scheduler CLIs directly."
        ),
    )
    p.add_argument("--raw", action="store_true", help="print full {ok,result|error} envelope")
    sub = p.add_subparsers(dest="command", required=True)

    d = sub.add_parser("describe", help="dump CompatibilityView-ish JSON if Host registered it")
    d.set_defaults(func=cmd_describe)

    c = sub.add_parser(
        "connect",
        help="attach via Host gate (never returns keys): connect <id> [interactive] | connect <id> -- <cmd…>",
    )
    c.add_argument("id")
    c.add_argument(
        "--timeout",
        type=int,
        default=60,
        help="one-shot command timeout seconds (interactive default 3600 via same flag)",
    )
    c.add_argument("--json", action="store_true", help="print one-shot result JSON")
    c.add_argument("--quiet-entry", action="store_true", help="do not print entry metadata line")
    c.set_defaults(func=cmd_connect, argv=[])

    sh = sub.add_parser("ssh", help="direct ssh with this agent's own key (roles with direct_ssh): ssh <id> [-- cmd…]")
    sh.add_argument("id")
    sh.add_argument("--regrant", action="store_true", help="request a new grant (e.g. after a Host restart)")
    sh.add_argument("--setup-only", action="store_true",
                    help="print the ssh config path (for scp/rsync -e 'ssh -F <config>') instead of connecting")
    sh.set_defaults(func=cmd_ssh, argv=[])
    sp = sub.add_parser("ssh-proxy", help=argparse.SUPPRESS)
    sp.add_argument("id")
    sp.add_argument("grant_id")
    sp.set_defaults(func=cmd_ssh_proxy)

    lease = sub.add_parser("lease", help="compute lease lifecycle (mirrors ComputeClient)")
    lease_sub = lease.add_subparsers(dest="lease_cmd", required=True)

    req = lease_sub.add_parser("request", help="request a lease; prints opaque id")
    req.add_argument(
        "--role",
        default="env",
        help=(
            "role (default: env); train = AgentGate GPU self-declare "
            "(pack1 train path — lease.* + --role train, not a missing tool)"
        ),
    )
    req.add_argument("--image", default=None, help="explicit image override; omitted uses the Host's configured role default")
    req.add_argument("--gpu", type=int, default=0)
    req.add_argument("--gpu-mem", type=int, default=None, dest="gpu_mem")
    req.add_argument("--cpu", type=float, default=2.0)
    req.add_argument("--mem", type=int, default=8, help="memory GiB")
    req.add_argument("--disk", type=int, default=20, help="disk GiB")
    req.add_argument(
        "--timeout",
        type=int,
        default=None,
        help="lease wall timeout seconds after READY (train default 7200, else 300)",
    )
    req.add_argument("--label", default="")
    req.add_argument("--shared", action="store_true", help="exclusive=False")
    req.add_argument("--json", action="store_true", help="print JSON {id} instead of bare id")
    req.set_defaults(func=cmd_lease_request)

    w = lease_sub.add_parser("wait", help="wait until READY or DONE")
    w.add_argument("id")
    w.add_argument("--until", choices=("READY", "DONE"), default="READY")
    w.add_argument("--timeout", type=float, default=7200,
                   help="wait for READY or DONE, default 7200 seconds")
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

    ev = sub.add_parser("eval", help="Host-mediated eval tools (optional; no gold)")
    ev_sub = ev.add_subparsers(dest="eval_cmd", required=True)

    tv = ev_sub.add_parser("task-view", help="hill-climb names only")
    tv.add_argument("--timeout", type=float, default=120)
    tv.set_defaults(func=cmd_eval_task_view)

    reference = ev_sub.add_parser("submit-reference", help="evaluate a configured immutable reference by ID")
    reference.add_argument("reference_id")
    reference.add_argument("--retry-failed", action="store_true", help="retry only a failed or cancelled reference evaluation")
    reference.add_argument("--timeout", type=float, default=120)
    reference.set_defaults(func=cmd_eval_submit_reference)

    subm = ev_sub.add_parser(
        "submit-attempt",
        help="submit workroot-relative artifact; Host scores",
    )
    subm.add_argument("--kind", required=True, help="Candidate kind declared by the task's evaluation configuration")
    subm.add_argument("--path", required=True, help="workroot-relative path")
    subm.add_argument("--rationale", default="")
    subm.add_argument("--changed-surface", default="", dest="changed_surface")
    subm.add_argument("--attempt-id", default="", dest="attempt_id")
    subm.add_argument("--async", action="store_true", dest="asynchronous", help="return an evaluation handle without waiting for scoring")
    subm.add_argument(
        "--timeout",
        type=float,
        default=14400,
        help="gate wait seconds (HEVAL on miss can be long)",
    )
    subm.add_argument("--parent", action="append", default=None, help="optional parent attempt ID(s) in the candidate lineage DAG")
    subm.add_argument("--branch-path", default=None, help="optional branch path tag for concurrent exploration")
    subm.set_defaults(func=cmd_eval_submit_attempt)

    lr = ev_sub.add_parser("last-result", help="projected aggregates; no gold")
    lr.add_argument("--timeout", type=float, default=120)
    lr.set_defaults(func=cmd_eval_last_result)

    for command in ("attempt-status", "wait", "cancel", "status"):
        lifecycle = ev_sub.add_parser(command, help="manage the configured evaluation lifecycle")
        if command != "status":
            lifecycle.add_argument("attempt_id")
        lifecycle.add_argument("--timeout", type=float, default=120)
        lifecycle.set_defaults(func=cmd_eval_lifecycle)

    final = ev_sub.add_parser("request-final", help="select a completed candidate, or keep a measured reference, on the Host")
    choice = final.add_mutually_exclusive_group(required=True)
    choice.add_argument("--attempt-id")
    choice.add_argument("--reference-id", help="keep this evaluated reference (e.g. the base model) when no candidate beats it")
    final.add_argument("--timeout", type=float, default=120)
    final.set_defaults(func=cmd_eval_request_final)

    cands = ev_sub.add_parser("candidates", help="list completed candidates and their lineage DAG (read-only)")
    cands.add_argument("--limit", type=int, default=None)
    cands.add_argument("--offset", type=int, default=0)
    cands.add_argument("--timeout", type=float, default=60)
    cands.set_defaults(func=cmd_eval_candidates)

    chk = ev_sub.add_parser("checkout", help="copy a frozen historical candidate into a workspace-relative directory")
    chk.add_argument("--attempt", required=True, help="completed attempt ID to check out")
    chk.add_argument("--dest", required=True, help="workspace-relative destination path")
    chk.add_argument("--overwrite", action="store_true", help="replace an existing destination directory/file")
    chk.add_argument("--timeout", type=float, default=60)
    chk.set_defaults(func=cmd_eval_checkout)

    rep = ev_sub.add_parser("replicate", help="re-evaluate an existing finalized attempt and merge mean/std/lcb")
    rep.add_argument("--attempt", required=True, help="completed attempt ID to re-measure")
    rep.add_argument("--timeout", type=float, default=600)
    rep.set_defaults(func=cmd_eval_replicate)

    ver = sub.add_parser("verify", help="Host-executed agent-defined proxy verification")
    ver_sub = ver.add_subparsers(dest="verify_cmd", required=True)
    vreg = ver_sub.add_parser("register", help="register a workspace verifier script")
    vreg.add_argument("--code", required=True, help="workspace-relative verifier script path")
    vreg.add_argument("--items", default=None, help="optional workspace-relative items file/dir")
    vreg.add_argument("--gpu", type=int, default=0)
    vreg.add_argument("--image", default=None)
    vreg.add_argument("--timeout", type=int, default=600)
    vreg.add_argument("--call-timeout", type=float, default=60)
    vreg.set_defaults(func=cmd_verify)
    vrun = ver_sub.add_parser("run", help="run a registered verifier on a candidate path")
    vrun.add_argument("--verifier-id", required=True)
    vrun.add_argument("--candidate", required=True, help="workspace-relative candidate path")
    vrun.add_argument("--candidate-id", default=None)
    vrun.add_argument("--call-timeout", type=float, default=660)
    vrun.set_defaults(func=cmd_verify)
    vls = ver_sub.add_parser("list", help="list registered proxy verifiers")
    vls.add_argument("--call-timeout", type=float, default=30)
    vls.set_defaults(func=cmd_verify)

    mem = sub.add_parser("mem", help="Host-managed persistent structured memory")
    mem_sub = mem.add_subparsers(dest="mem_cmd", required=True)
    mls = mem_sub.add_parser("list", help="list memory entries")
    mls.add_argument("--scope", choices=("run", "layer", "branch"), default=None)
    mls.add_argument("--scope-id", default=None)
    mls.add_argument("--kind", default=None)
    mls.add_argument("--include-superseded", action="store_true")
    mls.add_argument("--pinned-only", action="store_true")
    mls.add_argument("--limit", type=int, default=50)
    mls.add_argument("--max-bytes", type=int, default=None)
    mls.add_argument("--timeout", type=float, default=30)
    mls.set_defaults(func=cmd_mem)
    mrd = mem_sub.add_parser("read", help="read a memory entry")
    mrd.add_argument("id")
    mrd.add_argument("--max-bytes", type=int, default=None)
    mrd.add_argument("--timeout", type=float, default=30)
    mrd.set_defaults(func=cmd_mem)
    mup = mem_sub.add_parser("upsert", help="create or update a memory entry")
    mup.add_argument("--id", default=None)
    mup.add_argument("--scope", choices=("run", "layer", "branch"), default="branch")
    mup.add_argument("--scope-id", default=None)
    mup.add_argument("--kind", default="note")
    mup.add_argument("--title", default="")
    mup.add_argument("--content", required=True)
    mup.add_argument("--pinned", action="store_true")
    mup.add_argument("--evidence-ref", action="append", default=None)
    mup.add_argument("--expected-version", type=int, default=None)
    mup.add_argument("--timeout", type=float, default=30)
    mup.set_defaults(func=cmd_mem)
    msup = mem_sub.add_parser("supersede", help="mark an obsolete memory entry superseded")
    msup.add_argument("id")
    msup.add_argument("--new-id", default=None)
    msup.add_argument("--reason", default="")
    msup.add_argument("--timeout", type=float, default=30)
    msup.set_defaults(func=cmd_mem)
    mpro = mem_sub.add_parser("promote", help="promote an evidence-backed memory entry to a shared scope")
    mpro.add_argument("id")
    mpro.add_argument("--to-scope", choices=("run", "layer", "branch"), default="run")
    mpro.add_argument("--to-scope-id", default=None)
    mpro.add_argument("--evidence-ref", action="append", default=None)
    mpro.add_argument("--timeout", type=float, default=30)
    mpro.set_defaults(func=cmd_mem)
    mcore = mem_sub.add_parser("core", help="render compact core memory index")
    mcore.add_argument("--branch-path", default=None)
    mcore.add_argument("--max-bytes", type=int, default=None)
    mcore.add_argument("--timeout", type=float, default=30)
    mcore.set_defaults(func=cmd_mem)

    infer=sub.add_parser('infer',help='configured Target batch inference')
    infer_sub=infer.add_subparsers(dest='train_cmd',required=True)
    for command in ('describe','submit','status','wait'):
        operation=infer_sub.add_parser(command,allow_abbrev=False)
        if command=='submit':
            operation.add_argument('--path',required=True,help='request JSON file relative to submission workspace, not the probe-items file')
            operation.add_argument('--request-id',required=True,help='stable ID: 1-128 letters/digits/underscore/dot/hyphen, starting with a letter or digit; not JSON')
        if command in {'status','wait'}:operation.add_argument('job_id')
        operation.add_argument('--timeout',type=float,default=120)
        operation.set_defaults(func=cmd_training,operation_namespace='infer')
    train=sub.add_parser('train',help='configured Agent-requested training')
    train_sub=train.add_subparsers(dest='train_cmd',required=True)
    for command in ('describe','submit','status','wait','evaluate','cancel','abandon'):
        operation=train_sub.add_parser(command,allow_abbrev=False)
        if command=='submit':
            operation.add_argument('--path',required=True,help='request JSON file relative to submission workspace, not the dataset directory')
            operation.add_argument('--request-id',required=True,help='stable ID: 1-128 letters/digits/underscore/dot/hyphen, starting with a letter or digit; not JSON')
        if command in {'status','wait','evaluate','cancel','abandon'}:operation.add_argument('job_id')
        if command=='evaluate':
            operation.add_argument('--attempt-id',required=True)
            operation.add_argument('--rationale',required=True)
            operation.add_argument('--changed-surface',required=True)
        operation.add_argument('--timeout',type=float,default=120)
        operation.set_defaults(func=cmd_training)
    layer = sub.add_parser("layer", help="this layer's place in a layer stack: observe the layers below, "
                           "decide at an activation")
    layer_sub = layer.add_subparsers(dest="layer_cmd", required=True)
    for command, text in (("describe", "your layer index and the operations open to you"),
                          ("status", "the lower layer run, its live units and your open activation"),
                          ("upper", "what the layer above you runs, where your run declares see_upper: "
                                    "its cycle, its harness and its goal, and nothing of the evaluation "
                                    "beyond what you have already been told"),
                          ("propose", "offer the layer above you an edit of when it reviews you, where "
                                      "your run declares configure_upper: it commits or refuses it, and "
                                      "nothing changes until it does"),
                          ("answer_proposal", "accept or refuse what the layer below you proposed; "
                                               "an acceptance takes effect at your next boundary"),
                          ("history", "base task round scores, your activations and the lower harness versions"),
                          ("trajectory", "a lower layer's Monitor trajectory events"),
                          ("trace", "a lower layer Agent's harness events (reasoning, tool calls, results)"),
                          ("files", "list a directory of a lower layer's Agent workspace"),
                          ("read", "read a file of a lower layer's Agent workspace"),
                          ("diff", "diff frozen candidate snapshots between two completed rounds"),
                          ("commit", "apply your edited lower harness and end this activation"),
                          ("commit-loop", "give the cycle below a different loop structure and end this "
                                          "activation (when that cycle is a configured loop)"),
                          ("commit-patch", "give the cycle below a typed edit of its loop structure "
                                           "(multivac_rsi.loop_patch.v1) and end this activation"),
                          ("pass", "end this activation without a change"),
                          ("continue", "answer an idle report: send the lower Agent a message to keep trying, "
                                       "changing nothing, and end this activation"),
                          ("revert", "give the lower layer an earlier harness version and end this activation")):
        operation = layer_sub.add_parser(command, help=text)
        if command in {"trajectory", "trace", "files", "read", "diff"}:
            operation.add_argument("--layer", type=int, default=None,
                                   help="which layer below (default: the one directly below you)")
        if command == "trajectory":
            operation.add_argument("--after", type=int, default=0)
            operation.add_argument("--limit", type=int, default=100)
        if command == "trace":
            operation.add_argument("--offset", type=int, default=0, help="byte offset; continue with next_offset")
            operation.add_argument("--limit", type=int, default=262144, help="bytes to read")
            operation.add_argument("--max-chars", type=int, default=2000, help="per-field clip in projected events")
            operation.add_argument("--raw-lines", action="store_true", help="raw JSONL instead of projected events")
        if command in {"files", "read"}:
            operation.add_argument("path", nargs="?" if command == "files" else None, default=".")
        if command == "read":
            operation.add_argument("--offset", type=int, default=0)
            operation.add_argument("--limit", type=int, default=65536)
        if command == "diff":
            operation.add_argument("round_a", help="first round (e.g. 1, R01) or attempt_id")
            operation.add_argument("round_b", help="second round (e.g. 2, R02) or attempt_id")
            operation.add_argument("--stat", action="store_true",
                                   help="only return diff_stat without unified diff text")
            operation.add_argument("--max-chars", type=int, default=32768,
                                   help="max diff characters (clamped to [256, 131072])")
        if command == "revert":
            operation.add_argument("version", help="an earlier version such as v002 (multivac-rsi layer history)")
        if command == "commit-loop":
            # One or the other, and one of them: a loop commit with no
            # structure to hand down has nothing to mean.
            source = operation.add_mutually_exclusive_group(required=True)
            source.add_argument("--loop", metavar="PATH",
                                help="a JSON file holding the loop structure to hand down")
            source.add_argument("--loop-from-inventory", metavar="KEY",
                                help="a ready structure under this key of .rsi/inventory.json")
        if command == "commit-patch":
            source = operation.add_mutually_exclusive_group(required=True)
            source.add_argument("--patch", metavar="PATH",
                                help="a JSON file holding the multivac_rsi.loop_patch.v1 patch")
            source.add_argument("--patch-from-inventory", metavar="KEY",
                                help="a ready patch under this key of .rsi/inventory.json")
            operation.add_argument("--base-version", metavar="DIGEST", default=None,
                                   help="the digest of the structure the patch is written against "
                                        "(sets base_version; see `multivac-rsi layer status`)")
        if command == "commit":
            operation.add_argument("--reset-session", action="store_true", default=False,
                                   help="start a fresh native session for the lower Agent after applying this harness")
        if command in {"commit", "commit-loop", "commit-patch", "pass", "continue", "revert"}:
            operation.add_argument("-m", "--message", required=True,
                                   help=("the message the lower Agent receives" if command == "continue"
                                         else "what you decided and why"))
        operation.add_argument("--timeout", type=float, default=300)
        operation.set_defaults(func=cmd_layer)
    layer_ssh = layer_sub.add_parser("ssh", help="ssh into a unit of the layer below: ssh <lease> [-- cmd…]")
    layer_ssh.add_argument("lease", help="unit lease id from `multivac-rsi layer status`")
    layer_ssh.add_argument("--setup-only", action="store_true", help="print the ssh config path (for scp/rsync)")
    layer_ssh.add_argument("--regrant", action="store_true")
    layer_ssh.set_defaults(func=cmd_layer_ssh, argv=[])
    layer_proxy = sub.add_parser("layer-ssh-proxy", help=argparse.SUPPRESS)
    for name in ("lease", "grant_id"):
        layer_proxy.add_argument(name)
    layer_proxy.set_defaults(func=cmd_layer_ssh_proxy)
    observation = sub.add_parser("observation", help="your observation plan: the sources you can see and the "
                                 "derived channels you define (scripts whose output you then read)")
    observation_sub = observation.add_subparsers(dest="observation_cmd", required=True)
    for command, text in (("status", "plan version and digest, visible sources, your derived channels and their "
                                     "state, the definition template and limits"),
                          ("define", "define or change a derived channel (multivac_rsi.observation_channel.v1); its "
                                     "transform runs in its own offline CPU lease and its files appear under "
                                     "observations/<id>/ in your workspace")):
        operation = observation_sub.add_parser(command, help=text)
        if command == "define":
            source = operation.add_mutually_exclusive_group(required=True)
            source.add_argument("--channel", metavar="PATH", help="a JSON file holding one channel definition")
            source.add_argument("--patch", metavar="PATH",
                                help="a JSON file holding a whole multivac_rsi.loop_patch.v1 of define_channel ops")
            operation.add_argument("--base-version", metavar="DIGEST", default=None,
                                   help="the plan digest this is written against (default: the current one)")
            operation.add_argument("-m", "--message", required=True, help="what the channel is for")
        operation.add_argument("--timeout", type=float, default=120)
        operation.set_defaults(func=cmd_observation)
    run = sub.add_parser("run", help="operator commands on a run directory of this control host")
    run_sub = run.add_subparsers(dest="run_cmd", required=True)
    patch_loop = run_sub.add_parser(
        "patch-loop", help="queue a typed loop patch (multivac_rsi.loop_patch.v1) that the run applies at its "
                           "next round boundary, as author operator")
    patch_loop.add_argument("run_dir", help="the run directory whose configured loop to patch "
                                            "(a layered run's lower loop is children/<id>/run)")
    patch_loop.add_argument("patch", help="a JSON file holding the patch")
    patch_loop.add_argument("-m", "--message", default="", help="why")
    patch_loop.add_argument("--base-version", metavar="DIGEST", default=None,
                            help="sets base_version (default: the patch's own)")
    patch_loop.set_defaults(func=cmd_run_patch_loop)
    action = sub.add_parser("action", help="configured task actions selected before startup")
    action_sub = action.add_subparsers(dest="action_cmd", required=True)
    listing = action_sub.add_parser("list", help="declared actions and actual capabilities")
    listing.add_argument("--timeout", type=float, default=120)
    listing.set_defaults(func=cmd_task_action)
    for command in ("submit", "execute", "status", "wait"):
        operation = action_sub.add_parser(command)
        operation.add_argument("action")
        operation.add_argument("--path", required=True) if command == "submit" else operation.add_argument("method_id")
        if command == "submit":
            operation.add_argument("--request-id", default=None, help="reuse this ID only to retry the same frozen submission")
        operation.add_argument("--timeout", type=float, default=120)
        operation.set_defaults(func=cmd_task_action)
    workspace = sub.add_parser("workspace", help="manage mutable workspace snapshots under .rsi/snapshots")
    workspace_sub = workspace.add_subparsers(dest="workspace_cmd", required=True)
    ws_snap = workspace_sub.add_parser("snapshot", help="save a mutable workspace snapshot")
    ws_snap.add_argument("name", help="snapshot name (^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$)")
    ws_snap.add_argument("-m", "--message", "--note", dest="note", default="", help="optional snapshot note")
    ws_snap.add_argument("--force", action="store_true", help="overwrite an existing snapshot")
    ws_snap.set_defaults(func=cmd_workspace)

    ws_list = workspace_sub.add_parser("list", help="list workspace snapshots")
    ws_list.set_defaults(func=cmd_workspace)

    ws_checkout = workspace_sub.add_parser("checkout", help="restore a workspace snapshot")
    ws_checkout.add_argument("name", help="snapshot name to restore")
    ws_checkout.set_defaults(func=cmd_workspace)

    ws_delete = workspace_sub.add_parser("delete", help="delete a workspace snapshot")
    ws_delete.add_argument("name", help="snapshot name to delete")
    ws_delete.set_defaults(func=cmd_workspace)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    argv_list = list(sys.argv[1:] if argv is None else argv)
    renamed = legacy_identifiers.renamed_settings(directory=False)
    if renamed:
        print(json.dumps({"ok": False, "error": "refused: " + "; ".join(renamed)}))
        return EXIT_USAGE
    # `lease exec <id> -- cmd…` / `connect <id> -- cmd…`: split so opts parse; argv after --.
    exec_argv: list[str] | None = None
    connect_argv: list[str] | None = None
    if len(argv_list) >= 2 and argv_list[0] == "lease" and argv_list[1] == "exec" and "--" in argv_list:
        i = argv_list.index("--")
        argv_list, exec_argv = argv_list[:i], argv_list[i + 1 :]
    elif len(argv_list) >= 1 and (argv_list[0] in ("connect", "ssh") or argv_list[:2] == ["layer", "ssh"]) \
            and "--" in argv_list:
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
    if connect_argv is not None and getattr(args, "command", None) in ("connect", "ssh", "layer"):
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
    """Console-script alias: ``rsiconnect <lease_id>`` / ``rsiconnect <id> -- cmd…``."""
    args = list(sys.argv[1:] if argv is None else argv)
    return main(["connect", *args])
