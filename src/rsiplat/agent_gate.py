"""Host-side agent gate: Unix-domain JSON control plane for the agent CLI.

Design A (2026-09-17): the model resides in the harness and drives compute only
through the unified platform CLI (``rsiplat lease …``). This module is the
Host-side peer of that CLI.

* Socket path defaults to ``<run_dir>/agent.gate.sock``.
* One JSON object request → one JSON object response per connection.
* Backed by ``ComputeClient`` / ``PolicyGateway`` — never exposes ``rjob`` /
  ``sandboxctl`` / backend handles / secrets.
* ``RSI_AGENT_GATE`` env (socket path) is policy-injected into work-unit env
  when the gate is running so in-unit agents can find the socket.
"""

from __future__ import annotations

import enum
import json
import os
import select
import shutil
import socket
import subprocess
import threading
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, Callable, Mapping

from rsiplat.candidate import ArtifactRef
from rsiplat.compatibility import CompatibilityView
from rsiplat.compute.backend import BackendError, Capabilities
from rsiplat.compute.client import ComputeClient
from rsiplat.compute.gateway import PolicyGateway
from rsiplat.compute.lease import (
    MachineEntry,
    ExecResult,
    LeaseId,
    LeaseReceipt,
    LeaseRejected,
    LeaseSpec,
    LeaseState,
    Requester,
    Role,
    Usage,
)

# Env var name documented for agents / work units.
AGENT_GATE_ENV = "RSI_AGENT_GATE"


def _jsonable(obj: Any) -> Any:
    """Convert dataclasses / enums / frozensets into plain JSON structures.

    Never includes secret values — callers must not pass policy.env here.
    """
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, enum.Enum):
        return obj.value
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, Mapping):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(x) for x in obj]
    if isinstance(obj, (set, frozenset)):
        return sorted(_jsonable(x) for x in obj)
    if is_dataclass(obj) and not isinstance(obj, type):
        return {k: _jsonable(v) for k, v in asdict(obj).items()}
    if isinstance(obj, ArtifactRef):
        return {
            "id": obj.id,
            "sha256": obj.sha256,
            "size_bytes": obj.size_bytes,
            "name": obj.name,
            "is_dir": obj.is_dir,
        }
    return str(obj)


def _ok(result: Any) -> dict[str, Any]:
    return {"ok": True, "result": _jsonable(result)}


def _err(exc: BaseException, *, typ: str | None = None, code: str | None = None) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "type": typ or type(exc).__name__,
        "message": str(exc),
    }
    if code is not None:
        payload["code"] = code
    elif isinstance(exc, LeaseRejected):
        payload["code"] = exc.code
    return {"ok": False, "error": payload}


class AgentGateHandler:
    """Dispatch one JSON request against a ComputeClient (+ optional describe)."""

    def __init__(
        self,
        client: ComputeClient,
        *,
        artifacts_resolve: Callable[[ArtifactRef], Path] | None = None,
        describe_view: Callable[[], CompatibilityView | None] | None = None,
        default_image: str = "local:agent",
    ):
        self._client = client
        self._resolve = artifacts_resolve
        self._describe_view = describe_view
        self._default_image = default_image

    def handle(self, req: Mapping[str, Any]) -> dict[str, Any]:
        op = str(req.get("op") or "").strip()
        if not op:
            return _err(ValueError("missing op"), typ="ValueError")
        try:
            if op == "ping":
                return _ok({"pong": True})
            if op == "describe":
                return self._op_describe()
            if op == "lease.request":
                return self._op_request(req)
            if op == "lease.wait":
                return self._op_wait(req)
            if op == "lease.state":
                return self._op_state(req)
            if op == "lease.exec":
                return self._op_exec(req)
            if op == "lease.put":
                return self._op_put(req)
            if op == "lease.get":
                return self._op_get(req)
            if op == "lease.logs":
                return self._op_logs(req)
            if op == "lease.release":
                return self._op_release(req)
            if op == "lease.entry":
                return self._op_entry(req)
            if op == "lease.connect":
                return self._op_connect(req)
            return _err(ValueError(f"unknown op: {op}"), typ="ValueError")
        except LeaseRejected as e:
            return _err(e, typ="LeaseRejected", code=e.code)
        except BackendError as e:
            return _err(e, typ="BackendError")
        except KeyError as e:
            return _err(e, typ="KeyError")
        except FileNotFoundError as e:
            return _err(e, typ="FileNotFoundError")
        except ValueError as e:
            return _err(e, typ="ValueError")
        except Exception as e:  # noqa: BLE001 — surface honest error to CLI
            return _err(e)

    def _lease_id(self, req: Mapping[str, Any]) -> LeaseId:
        lid = req.get("id")
        if not lid:
            raise ValueError("missing lease id")
        return LeaseId(str(lid))

    def _op_describe(self) -> dict[str, Any]:
        if self._describe_view is None:
            return _ok(None)
        view = self._describe_view()
        if view is None:
            return _ok(None)
        return _ok(_compat_view_dict(view))

    def _op_request(self, req: Mapping[str, Any]) -> dict[str, Any]:
        role_raw = req.get("role", "env")
        role = Role(str(role_raw))
        image = str(req.get("image") or self._default_image)
        timeout_s = int(req.get("timeout_s", 300))
        spec = LeaseSpec(
            role=role,
            image=image,
            timeout_s=timeout_s,
            gpu=int(req.get("gpu", 0)),
            gpu_mem_gb=req.get("gpu_mem_gb"),
            cpu=float(req.get("cpu", 2.0)),
            mem_gb=int(req.get("mem_gb", 8)),
            disk_gb=int(req.get("disk_gb", 20)),
            exclusive=bool(req.get("exclusive", True)),
            label=str(req.get("label", "")),
        )
        lid = self._client.request(spec)
        return _ok({"id": str(lid)})

    def _op_wait(self, req: Mapping[str, Any]) -> dict[str, Any]:
        lid = self._lease_id(req)
        until = str(req.get("until") or "READY")
        timeout_s = float(req.get("timeout_s", 3600))
        st = self._client.wait(lid, until=until, timeout_s=timeout_s)
        out: dict[str, Any] = {"id": str(lid), "state": st.value}
        if st.value in ("READY", "RUNNING"):
            try:
                out["entry"] = self._client.machine_entry(lid).to_dict()
            except Exception as e:  # noqa: BLE001 — entry is best-effort on wait
                out["entry_error"] = f"{type(e).__name__}: {e}"
        return _ok(out)

    def _op_state(self, req: Mapping[str, Any]) -> dict[str, Any]:
        lid = self._lease_id(req)
        st = self._client.state(lid)
        return _ok({"id": str(lid), "state": st.value})

    def _op_exec(self, req: Mapping[str, Any]) -> dict[str, Any]:
        lid = self._lease_id(req)
        argv = req.get("argv")
        if not isinstance(argv, list) or not argv:
            raise ValueError("lease.exec requires non-empty argv list")
        timeout_s = int(req.get("timeout_s", 60))
        env = req.get("env")
        if env is not None and not isinstance(env, Mapping):
            raise ValueError("env must be a mapping if provided")
        res = self._client.exec(lid, [str(a) for a in argv], timeout_s, env)
        return _ok(_exec_result_dict(res))

    def _op_put(self, req: Mapping[str, Any]) -> dict[str, Any]:
        lid = self._lease_id(req)
        src = req.get("src")
        dst = req.get("dst")
        if not src or not dst:
            raise ValueError("lease.put requires src and dst")
        self._client.put(lid, str(src), str(dst))
        return _ok({"id": str(lid), "src": str(src), "dst": str(dst)})

    def _op_get(self, req: Mapping[str, Any]) -> dict[str, Any]:
        lid = self._lease_id(req)
        src = req.get("src")
        if not src:
            raise ValueError("lease.get requires src")
        ref = self._client.get(lid, str(src))
        out = req.get("out")
        out_path = None
        if out:
            if self._resolve is None:
                raise RuntimeError("artifact resolve not configured; cannot write --out")
            host_src = self._resolve(ref)
            out_path = Path(str(out))
            out_path.parent.mkdir(parents=True, exist_ok=True)
            if host_src.is_dir():
                import shutil

                if out_path.exists():
                    shutil.rmtree(out_path)
                shutil.copytree(host_src, out_path)
            else:
                import shutil

                shutil.copy2(host_src, out_path)
            out_path = str(out_path)
        return _ok({"id": str(lid), "ref": _jsonable(ref), "out": out_path})

    def _op_logs(self, req: Mapping[str, Any]) -> dict[str, Any]:
        lid = self._lease_id(req)
        since = req.get("since")
        lines = list(self._client.logs(lid, None if since is None else float(since)))
        return _ok({"id": str(lid), "lines": lines})

    def _op_release(self, req: Mapping[str, Any]) -> dict[str, Any]:
        lid = self._lease_id(req)
        receipt = self._client.release(lid)
        return _ok(_receipt_dict(receipt))

    def _op_entry(self, req: Mapping[str, Any]) -> dict[str, Any]:
        lid = self._lease_id(req)
        entry = self._client.machine_entry(lid)
        return _ok({"id": str(lid), "entry": entry.to_dict()})

    def _op_connect(self, req: Mapping[str, Any]) -> dict[str, Any]:
        """One-shot connect (argv required). Interactive connect is handled by the server."""
        lid = self._lease_id(req)
        argv = req.get("argv")
        if not isinstance(argv, list) or not argv:
            raise ValueError(
                "lease.connect (one-shot) requires non-empty argv; for interactive use mode=shell"
            )
        timeout_s = int(req.get("timeout_s", 60))
        res = self._client.connect_exec(lid, [str(a) for a in argv], timeout_s)
        out = _exec_result_dict(res)
        out["id"] = str(lid)
        out["entry"] = self._client.machine_entry(lid).to_dict()
        return _ok(out)



def _exec_result_dict(res: ExecResult) -> dict[str, Any]:
    return {
        "exit_code": res.exit_code,
        "stdout": res.stdout,
        "stderr": res.stderr,
        "duration_s": res.duration_s,
        "timed_out": res.timed_out,
        "ok": res.ok,
    }


def _receipt_dict(r: LeaseReceipt) -> dict[str, Any]:
    return {
        "lease": str(r.lease),
        "role": r.role.value,
        "final_state": r.final_state.value,
        "queued_s": r.queued_s,
        "provisioning_s": r.provisioning_s,
        "held_s": r.held_s,
        "gpu_count": r.gpu_count,
        "usage": _jsonable(r.usage if isinstance(r.usage, Usage) else r.usage),
        "infra_failure": r.infra_failure,
    }


def _compat_view_dict(view: CompatibilityView) -> dict[str, Any]:
    caps = view.backend
    caps_d: dict[str, Any]
    if isinstance(caps, Capabilities):
        caps_d = {
            "name": caps.name,
            "max_gpu_per_lease": caps.max_gpu_per_lease,
            "gpu_types": sorted(caps.gpu_types),
            "network_modes": sorted(m.value for m in caps.network_modes),
            "read_only_mounts": caps.read_only_mounts,
            "read_write_mounts": caps.read_write_mounts,
            "env_injection": caps.env_injection,
            "sessions": caps.sessions,
            "exclusive": caps.exclusive,
            "measures_gpu_time": caps.measures_gpu_time,
            "measures_gpu_idle": caps.measures_gpu_idle,
            "may_queue": caps.may_queue,
            "may_preempt": caps.may_preempt,
            "supports_pools": caps.supports_pools,
            "notes": caps.notes,
        }
    else:
        caps_d = _jsonable(caps)
    return {
        "backend": caps_d,
        "targets": [_jsonable(t) for t in view.targets],
        "features": sorted(view.features),
        "resources": {str(k): _jsonable(v) for k, v in dict(view.resources).items()},
    }


class AgentGateServer:
    """Background thread accepting Unix-domain connections for the agent gate."""

    def __init__(
        self,
        gateway: PolicyGateway,
        sock_path: str | Path,
        *,
        requester: Requester = Requester.AGENT,
        describe_view: Callable[[], CompatibilityView | None] | None = None,
        default_image: str = "local:agent",
    ):
        self.gateway = gateway
        self.sock_path = Path(sock_path)
        self._client = ComputeClient(gateway, requester)
        self._handler = AgentGateHandler(
            self._client,
            artifacts_resolve=gateway.artifacts.resolve,
            describe_view=describe_view,
            default_image=default_image,
        )
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._listen: socket.socket | None = None

    @property
    def path(self) -> Path:
        return self.sock_path

    def start(self) -> Path:
        if self._thread is not None and self._thread.is_alive():
            return self.sock_path
        if self.sock_path.exists():
            self.sock_path.unlink()
        self.sock_path.parent.mkdir(parents=True, exist_ok=True)
        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        srv.bind(str(self.sock_path))
        srv.listen(32)
        srv.settimeout(0.5)
        self._listen = srv
        self._stop.clear()
        self._thread = threading.Thread(target=self._serve_loop, name="rsiplat-agent-gate", daemon=True)
        self._thread.start()
        # Advertise to future work units via policy env.
        self.gateway.set_extra_policy_env(**{AGENT_GATE_ENV: str(self.sock_path)})
        return self.sock_path

    def stop(self) -> None:
        self._stop.set()
        if self._listen is not None:
            try:
                self._listen.close()
            except OSError:
                pass
            self._listen = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self.sock_path.exists():
            try:
                self.sock_path.unlink()
            except OSError:
                pass
        self.gateway.clear_extra_policy_env(AGENT_GATE_ENV)

    def _serve_loop(self) -> None:
        assert self._listen is not None
        while not self._stop.is_set():
            try:
                conn, _ = self._listen.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            try:
                self._handle_conn(conn)
            finally:
                try:
                    conn.close()
                except OSError:
                    pass

    def _handle_conn(self, conn: socket.socket) -> None:
        conn.settimeout(30.0)
        raw = _recv_json(conn)
        if raw is None:
            _send_json(conn, _err(ValueError("empty or invalid JSON request"), typ="ValueError"))
            return
        op = str(raw.get("op") or "")
        # Interactive connect: JSON ack (newline-terminated) then stdio bridge.
        if op == "lease.connect" and (
            raw.get("mode") == "shell"
            or raw.get("interactive") is True
            or not raw.get("argv")
        ):
            if isinstance(raw.get("argv"), list) and raw.get("argv"):
                _send_json(conn, self._handler.handle(raw))
                return
            self._handle_connect_shell(conn, raw)
            return
        _send_json(conn, self._handler.handle(raw))

    def _handle_connect_shell(self, conn: socket.socket, raw: Mapping[str, Any]) -> None:
        """Attach an interactive shell in the unit workdir; keys never leave the Host."""
        try:
            lid = self._handler._lease_id(raw)  # noqa: SLF001
            workdir, env, entry = self.gateway.connect_shell_info(lid)
        except Exception as e:  # noqa: BLE001
            _send_json(conn, _err(e))
            return
        ack = _ok(
            {
                "id": str(entry.lease_id),
                "mode": "interactive",
                "entry": entry.to_dict(),
            }
        )
        conn.sendall(
            (json.dumps(ack, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
        )
        shell = shutil.which("bash") or shutil.which("sh")
        if not shell:
            conn.sendall(b"rsiplat-connect: no bash/sh on Host\n")
            return
        run_env = {
            k: os.environ[k]
            for k in ("PATH", "TERM", "HOME", "USER", "LANG", "LC_ALL")
            if k in os.environ
        }
        run_env.update(env)
        run_env.setdefault("PS1", "rsiplat-job$ ")
        try:
            proc = subprocess.Popen(
                [shell, "-i"] if shell.endswith("bash") else [shell],
                cwd=str(workdir),
                env=run_env,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                bufsize=0,
            )
        except OSError as e:
            conn.sendall(f"rsiplat-connect: failed to spawn shell: {e}\n".encode())
            return
        assert proc.stdin is not None and proc.stdout is not None
        try:
            conn.settimeout(None)
            while True:
                ready, _, _ = select.select([conn, proc.stdout], [], [], 1.0)
                if proc.stdout in ready:
                    data = proc.stdout.read(65536)
                    if not data:
                        break
                    conn.sendall(data)
                if conn in ready:
                    try:
                        data = conn.recv(65536)
                    except OSError:
                        break
                    if not data:
                        break
                    try:
                        proc.stdin.write(data)
                        proc.stdin.flush()
                    except BrokenPipeError:
                        break
                if proc.poll() is not None:
                    while True:
                        data = proc.stdout.read(65536)
                        if not data:
                            break
                        conn.sendall(data)
                    break
        finally:
            try:
                proc.stdin.close()
            except OSError:
                pass
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    proc.kill()



def _recv_json(conn: socket.socket, max_bytes: int = 16 << 20) -> dict[str, Any] | None:
    buf = bytearray()
    while len(buf) < max_bytes:
        try:
            chunk = conn.recv(65536)
        except socket.timeout:
            break
        if not chunk:
            break
        buf.extend(chunk)
        # Complete object when we can decode a full JSON value.
        try:
            text = buf.decode("utf-8")
            obj = json.loads(text)
            if isinstance(obj, dict):
                return obj
            return None
        except (UnicodeDecodeError, json.JSONDecodeError):
            continue
    if not buf:
        return None
    try:
        obj = json.loads(buf.decode("utf-8"))
        return obj if isinstance(obj, dict) else None
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None


def _send_json(conn: socket.socket, obj: Mapping[str, Any]) -> None:
    data = json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    conn.sendall(data)


def call_gate(sock_path: str | Path, request: Mapping[str, Any], *, timeout_s: float = 60.0) -> dict[str, Any]:
    """Client helper: one request / one response over the agent gate socket."""
    path = str(sock_path)
    if not path:
        raise RuntimeError(f"{AGENT_GATE_ENV} is empty")
    if not Path(path).exists():
        raise FileNotFoundError(f"agent gate socket not found: {path}")
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.settimeout(timeout_s)
    try:
        s.connect(path)
        _send_json(s, request)
        s.shutdown(socket.SHUT_WR)
        raw = _recv_json(s)
        if raw is None:
            raise RuntimeError("empty response from agent gate")
        return raw
    finally:
        try:
            s.close()
        except OSError:
            pass


def gate_path_from_env(env: Mapping[str, str] | None = None) -> Path:
    e = env if env is not None else os.environ
    raw = e.get(AGENT_GATE_ENV)
    if not raw:
        raise RuntimeError(
            f"{AGENT_GATE_ENV} is not set; Host must start the agent gate "
            f"(host.start_agent_gate()) and inject the socket path."
        )
    return Path(raw)


__all__ = [
    "AGENT_GATE_ENV",
    "AgentGateHandler",
    "AgentGateServer",
    "call_gate",
    "gate_path_from_env",
]
