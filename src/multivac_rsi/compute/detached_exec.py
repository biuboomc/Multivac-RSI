"""Detached commands on a unit: started over one ssh call, observed over later ones.

A session used to be one blocking ssh command, so the connection that started
it was also the only thing that could report its end. Cutting that connection
(runs/ac001-val-ai4ai-double-20261107a and 20261107d lost ~9-10 h each to
"Connection ... closed by remote host") lost the report of a runner that, as
v02a5-detach-20261111a/b/c showed, kept running after the cut: sshd starts it
without a pty, so nothing signals it, and the Agent's Gate and model proxy are
separate TCP connections to the controller.

This module is the unit side of the tracked-execution contract
(``multivac_rsi.compute.execution``) for any backend that reaches its unit through a
shell channel. ``SUPERVISOR`` is a stdlib-only program the backend runs with
the unit's trusted interpreter, *outside* the research process boundary:

* ``begin`` claims ``<root>/<request_id>`` atomically (``mkdir``), records the
  request digest, double-forks a supervisor into its own session and returns
  as soon as the supervisor has written its pid file. The command's stdin is
  fed from memory through a pipe, so an exported environment (which carries
  credentials) never touches the disk.
* the supervisor owns the command: stdout/stderr go to files in the state
  directory, the wall and inactivity bounds of the old ``exec`` are applied
  here, a ``cancel`` file is honoured, and ``status.json`` is renamed into
  place when the command has ended -- the one authoritative exit record.
* ``observe`` / ``lookup`` / ``cancel`` only read that directory (or touch
  ``cancel``); none of them starts anything.

The state root must be outside every research-writable root: research
processes are confined by Landlock to those roots, so they can read the
record but not forge it. The backend checks that before using a root.
"""
from __future__ import annotations

import json
import re
import shlex
from collections.abc import Mapping, Sequence

from multivac_rsi.compute.backend import BackendError, BackendObservationError
from multivac_rsi.compute.execution import ExecutionHandle, ExecutionObservation, ExecutionRequest
from multivac_rsi.compute.lease import ExecResult

#: Request-env key a caller sets to ask for a no-progress bound on a detached
#: command (the old ``exec(inactivity_timeout_s=...)``). The backend removes it
#: before the command starts; it is never exported to the command.
INACTIVITY_ENV = "MULTIVAC_RSI_DETACHED_INACTIVITY_S"

#: Default state root on the unit. Not under /workspace, /job, /tmp or /dev/shm.
DEFAULT_STATE_ROOT = "/var/lib/multivac-rsi-exec"

#: A supervisor's state directory that has no pid file this long after it was
#: claimed never started its command.
START_GRACE_S = 120

SUPERVISOR = r'''
import json, os, signal, subprocess, sys, threading, time

def atomic(path, value):
    tmp = path + ".partial"
    with open(tmp, "w") as out:
        json.dump(value, out)
        out.flush(); os.fsync(out.fileno())
    os.replace(tmp, path)

def read(path, limit=None):
    try:
        with open(path, "rb") as f:
            if limit is not None:
                f.seek(0, 2); size = f.tell(); f.seek(max(0, size - limit))
            return f.read()
    except FileNotFoundError:
        return None

def alive(pid, marker):
    # The supervisor is a fork of the begin call, so its cmdline is that call's:
    # it names the op and this identity. A reused pid does not.
    try:
        with open("/proc/%d/cmdline" % pid, "rb") as f:
            words = f.read().split(b"\0")
    except OSError:
        return False
    return b"begin" in words and any(marker.encode() in word for word in words)

def supervise(d, args, script):
    devnull = os.open(os.devnull, os.O_RDWR)
    for fd in (0, 1, 2):
        os.dup2(devnull, fd)
    os.chdir("/")
    out = open(os.path.join(d, "stdout"), "wb")
    err = open(os.path.join(d, "stderr"), "wb")
    r = w = None
    if script is not None:
        r, w = os.pipe()
    started = time.time(); t0 = time.monotonic()
    proc = subprocess.Popen(args["argv"], stdin=r if r is not None else devnull, stdout=out, stderr=err,
                            start_new_session=True, close_fds=True)
    if r is not None:
        os.close(r)
        def feed():
            view = memoryview(script)
            try:
                while view:
                    view = view[os.write(w, view):]
            except OSError:
                pass
            finally:
                os.close(w)
        threading.Thread(target=feed, daemon=True).start()
    atomic(os.path.join(d, "pid.json"), {"supervisor": os.getpid(), "pid": proc.pid, "started_at": started})
    wall = float(args["timeout_s"]); quiet = float(args.get("inactivity_s") or 0)
    last_size = -1; last_change = time.monotonic(); verdict = None; cancelled = False
    while True:
        try:
            proc.wait(timeout=2.0)
            break
        except subprocess.TimeoutExpired:
            pass
        now = time.monotonic()
        if os.path.exists(os.path.join(d, "cancel")):
            verdict = "cancelled"; cancelled = True; break
        if now - t0 >= wall:
            verdict = "detached command timed out after %ds" % int(wall); break
        if quiet > 0:
            size = os.fstat(out.fileno()).st_size + os.fstat(err.fileno()).st_size
            if size != last_size:
                last_size, last_change = size, now
            elif now - last_change >= quiet:
                verdict = "detached command made no progress for %ds; treated as wedged" % int(now - last_change); break
    if verdict is not None:
        for sig, grace in ((signal.SIGTERM, 10.0), (signal.SIGKILL, 10.0)):
            try:
                os.killpg(proc.pid, sig)
            except OSError:
                pass
            try:
                proc.wait(timeout=grace); break
            except subprocess.TimeoutExpired:
                continue
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            pass
    out.close(); err.close()
    status = {"exit_code": 124 if verdict and not cancelled else proc.returncode,
              "timed_out": bool(verdict) and not cancelled, "cancelled": cancelled, "verdict": verdict,
              "duration_s": time.monotonic() - t0, "started_at": started, "ended_at": time.time()}
    if status["exit_code"] is None:
        status["exit_code"] = -9
    atomic(os.path.join(d, "status.json"), status)

def state(d, marker, full):
    sha = read(os.path.join(d, "request.sha256"))
    if sha is None:
        return {"state": "missing"}
    body = {"sha256": sha.decode().strip()}
    raw = read(os.path.join(d, "status.json"))
    if raw is not None:
        status = json.loads(raw)
        body.update(state="cancelled" if status.get("cancelled") else "completed", status=status)
        if full:
            body["stdout"] = (read(os.path.join(d, "stdout")) or b"").decode("utf-8", "replace")
            body["stderr"] = (read(os.path.join(d, "stderr")) or b"").decode("utf-8", "replace")
        return body
    pid = read(os.path.join(d, "pid.json"))
    if pid is None:
        age = time.time() - os.stat(os.path.join(d, "request.sha256")).st_mtime
        body["state"] = "pending" if age < float(START_GRACE) else "lost"
        return body
    record = json.loads(pid)
    body["pid"] = record
    if alive(int(record["supervisor"]), marker):
        body["state"] = "running"
        sizes = [os.path.getsize(os.path.join(d, n)) for n in ("stdout", "stderr") if os.path.exists(os.path.join(d, n))]
        body["output_bytes"] = sum(sizes)
        body["output_age_s"] = time.time() - max([os.path.getmtime(os.path.join(d, n)) for n in ("stdout", "stderr")
                                                  if os.path.exists(os.path.join(d, n))] or [record["started_at"]])
        return body
    # status.json is renamed into place before the supervisor exits; read again
    # so a supervisor that finished between the two reads is not called lost.
    if read(os.path.join(d, "status.json")) is not None:
        return state(d, marker, full)
    body["state"] = "lost"
    body["tail"] = (read(os.path.join(d, "stdout"), 65536) or b"").decode("utf-8", "replace")
    return body

def main():
    op, args = sys.argv[1], json.loads(sys.argv[2])
    root, ident = args["root"], args["id"]
    d = os.path.join(root, ident)
    marker = '"id": ' + json.dumps(ident)
    if op == "begin":
        os.makedirs(root, mode=0o700, exist_ok=True)
        try:
            os.mkdir(d, 0o700)
        except FileExistsError:
            print(json.dumps(state(d, marker, False))); return 0
        script = sys.stdin.buffer.read() if args.get("stdin") else None
        with open(os.path.join(d, "request.sha256"), "w") as f:
            f.write(args["sha256"] + "\n")
        first = os.fork()
        if first == 0:
            os.setsid()
            if os.fork() != 0:
                os._exit(0)
            try:
                supervise(d, args, script)
            finally:
                os._exit(0)
        os.waitpid(first, 0)
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline and not os.path.exists(os.path.join(d, "pid.json")):
            time.sleep(0.05)
        print(json.dumps(state(d, marker, False))); return 0
    if op == "observe":
        print(json.dumps(state(d, marker, True))); return 0
    if op == "cancel":
        if os.path.isdir(d):
            open(os.path.join(d, "cancel"), "a").close()
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline and os.path.isdir(d) and not os.path.exists(os.path.join(d, "status.json")):
            body = state(d, marker, False)
            if body["state"] in ("missing", "lost"):
                break
            time.sleep(0.5)
        print(json.dumps(state(d, marker, True))); return 0
    raise SystemExit("unknown op")

START_GRACE = START_GRACE_PLACEHOLDER
sys.exit(main())
'''.replace("START_GRACE_PLACEHOLDER", str(START_GRACE_S))

_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")


def supervisor_argv(python: str, op: str, arguments: Mapping) -> list[str]:
    """argv that runs the supervisor program for ``op`` with the unit's ``python``."""
    if not _ID.fullmatch(str(arguments.get("id", ""))):
        raise ValueError("detached execution identity is invalid")
    return [python, "-I", "-S", "-c", SUPERVISOR, op, json.dumps(dict(arguments), sort_keys=True)]


def split_inactivity(env: Mapping[str, str]) -> tuple[dict[str, str], int]:
    """The request env without the reserved inactivity key, and that key's value."""
    rest = dict(env)
    raw = rest.pop(INACTIVITY_ENV, "") or "0"
    try:
        quiet = max(0, int(float(raw)))
    except ValueError:
        raise ValueError(f"{INACTIVITY_ENV} must be a number of seconds") from None
    return rest, quiet


def command_script(env: Mapping[str, str], argv: Sequence[str]) -> str:
    """The stdin script that exports ``env`` and execs ``argv`` (for SSH ``exec`` channels)."""
    export = " ".join(f"{shlex.quote(str(k))}={shlex.quote(str(v))}" for k, v in env.items())
    return "export " + export + "\nexec " + " ".join(shlex.quote(a) for a in argv) + "\n"


def begin_arguments(root: str, request: ExecutionRequest, command: Sequence[str], *,
                    inactivity_s: int, stdin: bool) -> dict:
    return {"root": root, "id": request.request_id, "sha256": request.sha256, "argv": list(command),
            "timeout_s": int(request.timeout_s), "inactivity_s": int(inactivity_s), "stdin": bool(stdin)}


def parse_body(result: ExecResult, what: str) -> dict:
    """The supervisor's one JSON line, or an observation error that names ``what``."""
    if result.exit_code != 0 or result.timed_out:
        raise BackendObservationError(f"detached {what} did not answer (rc={result.exit_code})")
    for line in reversed((result.stdout or "").splitlines()):
        line = line.strip()
        if line.startswith("{"):
            try:
                body = json.loads(line)
            except ValueError:
                break
            if isinstance(body, dict) and "state" in body:
                return body
            break
    raise BackendObservationError(f"detached {what} answered without a state")


def handle_from(body: Mapping, request_id: str, expected_sha256: str | None = None) -> ExecutionHandle | None:
    if body.get("state") == "missing":
        return None
    sha = str(body.get("sha256", ""))
    if expected_sha256 is not None and sha != expected_sha256:
        raise BackendError("detached execution identity already binds a different request")
    return ExecutionHandle(request_id, sha)


def observation_from(body: Mapping, handle: ExecutionHandle) -> ExecutionObservation:
    state = body.get("state")
    if state == "missing":
        raise BackendObservationError("detached execution state is missing on the unit")
    if body.get("sha256") != handle.request_sha256:
        raise BackendObservationError("detached execution binding differs on the unit")
    if state == "completed":
        status = body["status"]
        return ExecutionObservation(handle, "completed", ExecResult(
            exit_code=int(status["exit_code"]), stdout=str(body.get("stdout", "")),
            stderr=str(body.get("stderr", "")) or (status.get("verdict") or ""),
            duration_s=float(status["duration_s"]), timed_out=bool(status["timed_out"])))
    if state == "cancelled":
        return ExecutionObservation(handle, "cancelled")
    if state == "lost":
        return ExecutionObservation(handle, "failed")
    if state in ("pending", "running"):
        return ExecutionObservation(handle, state)
    raise BackendObservationError(f"detached execution reported an unknown state {state!r}")
