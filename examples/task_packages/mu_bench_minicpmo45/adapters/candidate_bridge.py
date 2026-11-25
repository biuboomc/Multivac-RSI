"""The fixed side of the candidate tool protocol: loader, gate, side process.

The Agent may change how the model is told about tools, how its output is read
as tool calls, and how a tool result is written back. It may change nothing
else: not the session rules, not the audio ticks, not the pacing, not the
episode, and above all not the instruments that choose cases and collect
scores. This file is what makes that boundary a boundary rather than a promise.

Three layers, strongest first, and each one is named in the receipt so a reader
never has to assume which of them was actually in force:

1. **The process.** The three functions run in a side process started by
   ``start()``: scrubbed environment, a working directory holding only the
   candidate file, ``python -I`` so neither that directory nor the caller's
   ``PYTHONPATH`` is importable, and a pipe that carries the public system
   prompt, the tool schemas, the model's own text and the environment's real
   tool results. The case object lives in the caller's memory and is never
   serialized into that pipe, so the answers are not withheld from the
   candidate -- they never arrive.
2. **Four namespaces.** Mount, so every directory holding cases, judges or
   scores is covered with an empty tmpfs and a hard-coded absolute path finds
   nothing. PID with a fresh ``/proc``, because without it layer 1 is not
   true: ``/proc/<ppid>/environ`` hands over the parent's environment --
   credentials included -- and ``/proc/<ppid>/root`` walks the parent's mounts
   straight past the mask. Network, because a pure function of its arguments
   has nothing to reach, and the alternative is a process that can post what
   it finds. Measured on the control host: mount alone leaves 194 processes
   readable in ``/proc``; all four leave three and a loopback that is down.
   Also measured: the same module reading a case file by absolute path gets
   ``FileNotFoundError`` with the mask and the case JSON without it. So a
   kernel that refuses these namespaces refuses the evaluation, unless the run
   declares ``require_mount_mask: false`` -- which is in the evaluator
   fingerprint, and which gives up all four layers at once, not just the mask.
3. **The static gate.** Before loading, the module is parsed and refused if it
   imports anything outside a small pure-computation allowlist, touches the
   filesystem, starts a process, or names the measuring instruments. This is a
   real threshold and a bypassable one: determined code gets around a static
   check. It is here to turn an accident into a refusal, not to be the barrier.

The order matters for how a result may be read. Layer 3 alone would be a
detector; layers 1 and 2 are why the isolation test passes with layer 3 turned
off, which is the only version of that test worth running.
"""
from __future__ import annotations

import ast
import hashlib
import json
import os
from pathlib import Path
import resource
import selectors
import shutil
import signal
import subprocess
import sys
import tempfile
import time

#: Frozen with the interface. A candidate written against v1 keeps working.
INTERFACE_VERSION = "mu-bench.tool-protocol.v1"
FUNCTIONS = ("instructions", "parse", "format_result")
#: The candidate file inside a submitted artifact.
CANDIDATE_RELATIVE_PATH = "harness/tool_protocol.py"

#: Seconds one candidate call may take before it is a failure.
CALL_TIMEOUT_S = 5.0
#: The namespaces the side process gets. ``pid`` with a fresh ``/proc`` is not
#: optional: without it the parent's environment and mount view are readable
#: through ``/proc``, and the scrubbing and the mask are both undone.
NAMESPACES = ("mount", "pid", "net")
#: Limits on the side process itself, so an accident costs a case rather than
#: the lease. The lease's own container is the outer bound and the one that
#: stops an aggregate (a fork bomb); these stop the ordinary single-process
#: mistakes -- a runaway allocation, an infinite loop, a file that fills a disk.
ADDRESS_SPACE_BYTES = 2 * 1024 * 1024 * 1024
CPU_SECONDS = 1800
FILE_SIZE_BYTES = 64 * 1024 * 1024
OPEN_FILES = 64
#: Bounds on what one call may hand back. A candidate cannot make the fixed
#: side hold an unbounded amount of its output.
MAX_INSTRUCTIONS_BYTES = 32768
MAX_EVENTS = 64
MAX_NAME_CHARS = 128
MAX_ARGUMENTS_BYTES = 8192
MAX_STATE_BYTES = 65536
MAX_RECORD_BYTES = 16384
MAX_RECORD_KEYS = 8
#: Fields of a tool-result record the fixed side owns. A candidate that names
#: one is refused rather than silently overwritten: it was trying to decide
#: something that is not its decision.
RESERVED_RECORD_KEYS = frozenset({"kind", "call_id", "is_error", "request_response", "protocol"})

#: Modules a pure text protocol can need. Everything else is refused.
IMPORT_ALLOWLIST = frozenset({
    "json", "re", "math", "string", "textwrap", "unicodedata", "base64", "binascii",
    "collections", "collections.abc", "dataclasses", "enum", "functools", "itertools",
    "operator", "typing", "copy", "difflib", "html", "urllib.parse", "uuid", "random",
})
#: Builtins that read the world or make new code out of strings.
FORBIDDEN_NAMES = frozenset({
    "open", "eval", "exec", "compile", "__import__", "input", "breakpoint",
    "globals", "locals", "vars", "memoryview", "exit", "quit", "help",
})
#: Attribute names that reach a filesystem, a process or an import.
FORBIDDEN_ATTRIBUTES = frozenset({
    "read_text", "read_bytes", "write_text", "write_bytes", "open", "listdir", "scandir",
    "walk", "glob", "rglob", "iterdir", "system", "popen", "spawn", "spawnv", "fork",
    "execv", "execve", "run", "check_output", "check_call", "Popen", "import_module",
    "spec_from_file_location", "module_from_spec", "load_module", "exec_module",
    "loads_from_file", "connect", "socket", "urlopen", "urlretrieve", "request",
})
#: The instruments. A candidate that names one is refused by name: the
#: refusal is about the surface, not about what the code would have done.
INSTRUMENT_WORDS = (
    "runner.py", "evaluation.py", "catalog.json", "overlay.py", "native_tools",
    "release_receipt", "rice_score", "atc_score", "score.json", "per_case",
    "expected_tool_actions", "required_answer_facts", "state_assertions",
    "final_success_conditions", "goal_criteria", "capability_assertions",
    "cases/tool_free", "cases/tool_augmented", "mubench", "experiments.",
)

#: Set by the overlay before the adapter is built, so a failure can be charged
#: to the case it happened in rather than to the whole track.
_CASE_ID = None


class CandidateProtocolError(RuntimeError):
    """The candidate's own code failed: crashed, timed out or broke the shape.

    This is not a model failure and not a malformed frame from the model --
    those are ordinary ``tool_protocol_error`` events the benchmark already
    understands. This is the submitted module failing to be the interface, and
    it is charged to the case it happened in.
    """


def bind_case(case_id):
    """Name the case the next episode is about to run."""
    global _CASE_ID
    _CASE_ID = str(case_id)


def record_failure(reason):
    """Append one line to the file the runner reads when it scores.

    A candidate failure must cost the case its score and must not quietly
    shrink the denominator, so the fact is written where the scorer looks
    rather than only into a log.
    """
    path = os.environ.get("MULTIVAC_CANDIDATE_HARNESS_ERRORS")
    if not path:
        return
    line = json.dumps({"case_id": _CASE_ID, "reason": str(reason)[:500],
                       "time": time.time()}, allow_nan=False)
    with open(path, "a", encoding="utf-8") as stream:
        stream.write(line + "\n")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# --------------------------------------------------------------- the static gate
def _import_names(node):
    if isinstance(node, ast.Import):
        return [alias.name for alias in node.names]
    root = node.module or ""
    if node.level:
        return ["."]
    return [root] + [root + "." + alias.name for alias in node.names]


def static_check(source, *, where="candidate tool protocol"):
    """Refuse a module that is not a pure function of its arguments.

    Bypassable by construction -- a static reading of Python cannot be
    otherwise -- and kept anyway: it turns the common accident (a candidate
    that reads a file because reading a file is how the author debugged it)
    into a refusal with a reason, before anything runs.
    """
    tree = ast.parse(source)
    lowered = source.lower()
    for word in INSTRUMENT_WORDS:
        if word in lowered:
            raise CandidateProtocolError(
                where + " names a measuring instrument: " + word)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for name in _import_names(node):
                if name not in IMPORT_ALLOWLIST:
                    raise CandidateProtocolError(
                        where + " may not import " + repr(name))
        elif isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES:
            raise CandidateProtocolError(where + " may not use " + node.id)
        elif isinstance(node, ast.Attribute):
            if node.attr in FORBIDDEN_ATTRIBUTES:
                raise CandidateProtocolError(
                    where + " may not reach " + node.attr + "()")
            if node.attr.startswith("__") and node.attr.endswith("__"):
                raise CandidateProtocolError(
                    where + " may not use the attribute " + node.attr)
    return True


# ------------------------------------------------------------- the mount namespace
MASK_SCRIPT = """#!/bin/sh
# Cover every directory holding cases, judges or scores with an empty tmpfs,
# inside this process's own mount namespace only, then become the sidecar.
set -e
while [ "$1" != "--" ]; do
  mount -t tmpfs -o size=64k,mode=0500 tmpfs "$1"
  shift
done
shift
exec "$@"
"""

#: ``--fork`` so the sidecar is the new PID namespace's first process and
#: ``--mount-proc`` so its ``/proc`` describes that namespace and not the host.
UNSHARE = ["unshare", "--map-root-user", "--mount", "--pid", "--fork", "--mount-proc", "--net"]


def masking_available():
    """Can this kernel give an unprivileged process all four namespaces?

    One probe for all of them rather than one each: the side process is
    launched once, so a kernel that grants three of the four is a kernel this
    evaluation cannot run on, and knowing which three would change nothing.
    """
    if not shutil.which("unshare") or not shutil.which("mount"):
        return False
    probe = tempfile.mkdtemp(prefix="mu-mask-probe-")
    try:
        done = subprocess.run(
            UNSHARE + ["--", "/bin/sh", "-c", "mount -t tmpfs -o size=64k tmpfs " + probe],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=20)
        return done.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False
    finally:
        shutil.rmtree(probe, ignore_errors=True)


def _limits():
    """Applied in the child between fork and exec, so ``unshare`` inherits them."""
    for which, value in ((resource.RLIMIT_AS, ADDRESS_SPACE_BYTES),
                         (resource.RLIMIT_CPU, CPU_SECONDS),
                         (resource.RLIMIT_FSIZE, FILE_SIZE_BYTES),
                         (resource.RLIMIT_NOFILE, OPEN_FILES),
                         (resource.RLIMIT_CORE, 0)):
        soft, hard = resource.getrlimit(which)
        ceiling = value if hard in (resource.RLIM_INFINITY,) else min(value, hard)
        resource.setrlimit(which, (ceiling, ceiling))


# ------------------------------------------------------------------- the bridge
class Bridge:
    """The only way to reach a tool protocol, the package's default included."""

    def __init__(self, module_path, *, sandbox, sidecar, mask_paths=(),
                 call_timeout_s=CALL_TIMEOUT_S, mask=None, require_mask=True):
        self.module_path = Path(module_path).resolve()
        self.sandbox = Path(sandbox).resolve()
        self.sidecar = Path(sidecar).resolve()
        self.mask_paths = [str(Path(p).resolve()) for p in mask_paths]
        # A mask over an ancestor of the sandbox would hide the candidate file
        # and the sidecar from the process that has to load them, and the
        # failure reads as "the protocol would not start" rather than as the
        # configuration mistake it is.
        for masked in self.mask_paths:
            if self.sandbox == Path(masked) or Path(masked) in self.sandbox.parents:
                raise CandidateProtocolError(
                    "a masked directory (%s) holds the sandbox the candidate is loaded from"
                    % masked)
        self.call_timeout_s = float(call_timeout_s)
        self.module_sha256 = digest(self.module_path)
        self.mask = masking_available() if mask is None else bool(mask)
        self.require_mask = bool(require_mask)
        self.mount_masked = False
        self.calls = {name: 0 for name in FUNCTIONS}
        self.failures = 0
        self.starts = 0
        self._sequence = 0
        self._process = None
        self._pending = b""
        self._selector = None
        self._stderr = None

    # ---- lifecycle
    def _argv(self, masked):
        inner = [sys.executable, "-I", str(self.sandbox / self.sidecar.name),
                 str(self.sandbox / self.module_path.name)]
        if masked:
            script = self.sandbox / "mask.sh"
            script.write_text(MASK_SCRIPT, encoding="utf-8")
            return (UNSHARE + ["--", "/bin/sh", str(script)]
                    + self.mask_paths + ["--"] + inner)
        return inner

    def start(self):
        """Materialize the sandbox and bring the side process up.

        A masked launch the kernel refuses is a refusal, not a downgrade: the
        mask is the layer that stops a hard-coded absolute path, so without it
        the claim this interface exists to make is not true. A run that knows
        its host cannot provide one passes ``require_mask=False``, and then the
        weaker isolation is in the receipt and in the fingerprint rather than
        in nobody's notes.
        """
        self.sandbox.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(self.sidecar, self.sandbox / self.sidecar.name)
        shutil.copyfile(self.module_path, self.sandbox / self.module_path.name)
        want_mask = bool(self.mask and self.mask_paths)
        # Nothing to mask is not a weaker isolation, it is none: the
        # namespaces are only entered on the masked path, so a plumbing
        # mistake that left the mask list empty would run the candidate in the
        # evaluation's own namespaces while the receipt still said sidecar.
        if self.require_mask and not self.mask_paths:
            raise CandidateProtocolError(
                "no directory to mask: the runner names the case tree and the scored "
                "evidence, and without them the side process shares the evaluation's "
                "namespaces; declare require_mount_mask false to measure anyway")
        if self.require_mask and self.mask_paths and not self.mask:
            raise CandidateProtocolError(
                "this kernel refuses an unprivileged mount namespace, so a candidate tool "
                "protocol could read a case through a hard-coded path and the parent's "
                "environment through /proc; declare require_mount_mask false to measure anyway")
        try:
            self._launch(want_mask)
        except CandidateProtocolError:
            if not want_mask:
                raise
            if self.require_mask:
                raise
            self._kill()
            self._launch(False)
        return self

    def _launch(self, masked):
        # A scrubbed environment: nothing naming the upstream tree, no
        # PYTHONPATH, no proxy or credential variables to reach outward with.
        environment = {"PATH": "/usr/bin:/bin", "LC_ALL": "C.UTF-8",
                       "PYTHONDONTWRITEBYTECODE": "1", "HOME": str(self.sandbox)}
        self._stderr = (self.sandbox / "sidecar.err").open("ab")
        self._process = subprocess.Popen(
            self._argv(masked), cwd=str(self.sandbox), env=environment,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self._stderr,
            # Its own process group: ``unshare --fork`` means there is a child
            # behind the process we hold, and a timeout has to end both.
            start_new_session=True, preexec_fn=_limits)
        self.starts += 1
        self._pending = b""
        self._selector = selectors.DefaultSelector()
        self._selector.register(self._process.stdout.fileno(), selectors.EVENT_READ)
        hello = self._receive(time.monotonic() + max(self.call_timeout_s, 10.0))
        if hello.get("ready") is not True:
            raise CandidateProtocolError(
                "candidate tool protocol did not load: " + str(hello.get("error"))[:800])
        if hello.get("interface_version") != INTERFACE_VERSION:
            raise CandidateProtocolError("sidecar speaks a different interface version")
        self.mount_masked = masked

    def close(self):
        if self._process is None:
            return
        try:
            self._send({"call": "shutdown"})
            self._process.wait(timeout=5)
        except (CandidateProtocolError, OSError, subprocess.SubprocessError):
            pass
        finally:
            self._kill()

    def _kill(self):
        if self._process is not None and self._process.poll() is None:
            try:
                os.killpg(os.getpgid(self._process.pid), signal.SIGKILL)
            except (OSError, ProcessLookupError):
                self._process.kill()
            self._process.wait()
        if self._selector is not None:
            self._selector.close()
            self._selector = None
        if self._stderr is not None:
            self._stderr.close()
            self._stderr = None
        self._process = None

    def _ensure(self):
        """A dead side process is restarted; the restart is in the receipt.

        A candidate that crashed on one case has already cost that case its
        score. It has not cost the rest of the track its measurement, so the
        next episode gets a fresh process rather than a poisoned one.
        """
        if self._process is None or self._process.poll() is not None:
            self._kill()
            self.start()

    # ---- the pipe
    def _send(self, body):
        if self._process is None:
            raise CandidateProtocolError("candidate tool protocol is not running")
        try:
            self._process.stdin.write((json.dumps(body, allow_nan=False) + "\n").encode("utf-8"))
            self._process.stdin.flush()
        except (OSError, ValueError) as error:
            raise CandidateProtocolError("candidate tool protocol stopped reading: %s" % error)

    def _receive(self, deadline):
        while b"\n" not in self._pending:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise CandidateProtocolError("candidate tool protocol exceeded %.1fs"
                                             % self.call_timeout_s)
            if not self._selector.select(min(remaining, 0.5)):
                continue
            try:
                chunk = os.read(self._process.stdout.fileno(), 65536)
            except OSError as error:
                raise CandidateProtocolError("candidate tool protocol pipe failed: %s" % error)
            if not chunk:
                raise CandidateProtocolError("candidate tool protocol process exited")
            self._pending += chunk
            if len(self._pending) > 4 * 1024 * 1024:
                raise CandidateProtocolError("candidate tool protocol returned too much")
        line, _, self._pending = self._pending.partition(b"\n")
        try:
            return json.loads(line.decode("utf-8"))
        except (ValueError, UnicodeDecodeError) as error:
            raise CandidateProtocolError("candidate tool protocol wrote nonsense: %s" % error)

    def _call(self, name, body):
        self._ensure()
        self.calls[name] += 1
        try:
            self._send(dict(body, call=name))
            reply = self._receive(time.monotonic() + self.call_timeout_s)
        except CandidateProtocolError:
            self.failures += 1
            self._kill()
            raise
        if reply.get("ok") is not True:
            self.failures += 1
            raise CandidateProtocolError("candidate %s() raised: %s"
                                         % (name, str(reply.get("error"))[:800]))
        return reply

    # ---- the three functions
    def instructions(self, system_prompt, tools):
        reply = self._call("instructions", {"system_prompt": system_prompt, "tools": list(tools)})
        value = reply.get("value")
        if not isinstance(value, str) or not value.strip():
            raise CandidateProtocolError("instructions() must return a non-empty string")
        if len(value.encode("utf-8")) > MAX_INSTRUCTIONS_BYTES:
            raise CandidateProtocolError("instructions() returned more than %d bytes"
                                         % MAX_INSTRUCTIONS_BYTES)
        return value

    def parse(self, delta_text, state):
        reply = self._call("parse", {"delta_text": str(delta_text), "state": state})
        events, new_state = reply.get("events"), reply.get("state")
        if not isinstance(events, list) or len(events) > MAX_EVENTS:
            raise CandidateProtocolError("parse() must return at most %d events" % MAX_EVENTS)
        if len(json.dumps(new_state, allow_nan=False).encode("utf-8")) > MAX_STATE_BYTES:
            raise CandidateProtocolError("parse() state exceeds %d bytes" % MAX_STATE_BYTES)
        out = []
        for event in events:
            out.append(self._event(event))
        return out, new_state

    def _event(self, event):
        """Validate one event and give an accepted call its identifier here.

        The identifier is the fixed side's, never the candidate's: call
        identity is what the audit record, the acknowledgement check and the
        environment's own authorization all key on, so a candidate cannot
        choose it, reuse it or collide it.
        """
        if not isinstance(event, dict):
            raise CandidateProtocolError("parse() events must be objects")
        kind = event.get("type")
        if kind == "tool_protocol_error":
            if set(event) - {"type", "reason"} or not isinstance(event.get("reason"), str):
                raise CandidateProtocolError("a protocol error carries only a reason string")
            return {"type": "tool_protocol_error", "reason": event["reason"][:MAX_NAME_CHARS]}
        if kind != "tool_call":
            raise CandidateProtocolError("unknown parse() event type: " + repr(kind))
        if set(event) != {"type", "name", "arguments"}:
            raise CandidateProtocolError(
                "a tool call carries exactly a name and arguments; the fixed side assigns its id")
        name, arguments = event["name"], event["arguments"]
        if not isinstance(name, str) or not name or len(name) > MAX_NAME_CHARS:
            raise CandidateProtocolError("tool call name must be a short non-empty string")
        if not isinstance(arguments, dict):
            raise CandidateProtocolError("tool call arguments must be an object")
        if len(json.dumps(arguments, allow_nan=False).encode("utf-8")) > MAX_ARGUMENTS_BYTES:
            raise CandidateProtocolError("tool call arguments exceed %d bytes" % MAX_ARGUMENTS_BYTES)
        self._sequence += 1
        return {"type": "native_tool_call", "id": "native-call-%06d" % self._sequence,
                "name": name, "arguments": arguments}

    def format_result(self, call_id, result, is_error):
        reply = self._call("format_result", {"call_id": call_id, "result": result,
                                             "is_error": bool(is_error)})
        record = reply.get("value")
        if not isinstance(record, dict):
            raise CandidateProtocolError("format_result() must return an object")
        if "result" not in record:
            raise CandidateProtocolError("format_result() must carry the tool's result")
        if len(record) > MAX_RECORD_KEYS:
            raise CandidateProtocolError("format_result() returned more than %d fields"
                                         % MAX_RECORD_KEYS)
        reserved = sorted(set(record) & RESERVED_RECORD_KEYS)
        if reserved:
            raise CandidateProtocolError("format_result() may not set " + ", ".join(reserved))
        try:
            size = len(json.dumps(record, allow_nan=False).encode("utf-8"))
        except (TypeError, ValueError) as error:
            raise CandidateProtocolError("format_result() returned non-JSON: %s" % error)
        if size > MAX_RECORD_BYTES:
            raise CandidateProtocolError("format_result() returned more than %d bytes"
                                         % MAX_RECORD_BYTES)
        return record

    # ---- what a reader is told
    def receipt(self):
        return {"interface_version": INTERFACE_VERSION,
                "module_sha256": self.module_sha256,
                "module_name": self.module_path.name,
                "mode": "sidecar",
                "mount_masked": self.mount_masked,
                "namespaces": list(NAMESPACES) if self.mount_masked else [],
                "mount_mask_required": self.require_mask,
                "masked_paths": len(self.mask_paths) if self.mount_masked else 0,
                "call_timeout_s": self.call_timeout_s,
                "calls": dict(self.calls), "failures": self.failures,
                "process_starts": self.starts}


def load(module_path, *, sandbox, sidecar, mask_paths=(), call_timeout_s=CALL_TIMEOUT_S,
         gate=True, mask=None, require_mask=True):
    """Load a tool protocol -- the package default or a candidate -- and run it.

    ``gate`` turns the static check off. Only the isolation test passes false:
    it has to, because a test that lets the static check refuse the malicious
    module proves the static check and says nothing about the isolation.
    """
    module_path = Path(module_path)
    if gate:
        static_check(module_path.read_text(encoding="utf-8"),
                     where="candidate tool protocol " + module_path.name)
    return Bridge(module_path, sandbox=sandbox, sidecar=sidecar, mask_paths=mask_paths,
                  call_timeout_s=call_timeout_s, mask=mask, require_mask=require_mask).start()
