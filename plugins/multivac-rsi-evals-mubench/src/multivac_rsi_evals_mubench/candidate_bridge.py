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
2. **A read cover**, built by the platform's own trusted launcher
   (``multivac_rsi.compute.process_boundary``): a Landlock domain that denies
   reads under the roots this evaluation writes -- the scratch tree and the
   run directory, which together hold the cases, the judges, the scores and
   the credentials this run mints for its own services -- while the sandbox
   the candidate is loaded from stays writable. ``deny_listing`` is asked for
   as well, so a denied root gives up its file names and not only their
   contents.

   This used to be four namespaces entered with ``unshare``, and that could
   never have worked here: an evaluation worker has already been through that
   same launcher, which leaves it uid 0 with **no capability at all**
   (measured in a lease on 2026-11-29: ``CapEff 0000000000000000``,
   ``NoNewPrivs 1``), and every ``unshare`` line is refused with EPERM.
   Landlock needs no capability -- only ``no_new_privs``, which is already
   set -- and its domains nest and intersect, so what is built here can only
   be narrower than what the worker already has.

   Two things the cover does not do, named here because the receipt names
   them too. The parent's environment is not a filesystem right: it is closed
   separately, by the evaluation making itself undumpable before this process
   starts (``prctl(PR_SET_DUMPABLE, 0)``, measured to turn
   ``/proc/<ppid>/environ``, ``maps`` and ``cwd`` into EACCES for a
   capability-less child while ``cmdline`` and ``status`` stay readable). And
   the network stays whatever the worker had: a network namespace needs
   CAP_SYS_ADMIN, so this process can reach what the evaluation can reach. A
   pure function of its arguments has nothing to reach, and the static gate
   refuses the names it would reach with, but that is a gate and not a
   boundary -- so "network open" is in the record rather than in nobody's
   notes.

   None of this is believed on the mechanism's word. The side process
   measures its own cover from inside and reports what it could read; a
   reachable case file, a listable root or a readable parent environment is a
   refusal, not a line in a log.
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
import ctypes
import errno
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import selectors
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time

#: Frozen with the interface. A candidate written against v1 keeps working.
INTERFACE_VERSION = "mu-bench.tool-protocol.v1"
FUNCTIONS = ("instructions", "parse", "format_result")
#: The candidate file inside a submitted artifact.
CANDIDATE_RELATIVE_PATH = "harness/tool_protocol.py"

#: Seconds one candidate call may take before it is a failure.
CALL_TIMEOUT_S = 5.0
#: Whether the side process inherits the file descriptors the evaluation
#: holds open. It must not: a descriptor opened before the mask was applied
#: still reads the file it was opened on, mask or no mask, so an inherited
#: handle on a credentials file walks straight past layer 2. Python has made
#: its own descriptors non-inheritable since 3.4, which is the first layer;
#: this is the second, and it is the one that holds for a descriptor some
#: library deliberately marked inheritable.
CLOSE_INHERITED_FDS = True
#: Limits on the side process itself, so an accident costs a case rather than
#: the lease. The lease's own container is the outer bound and the one that
#: stops an aggregate (a fork bomb); these stop the ordinary single-process
#: mistakes -- a runaway allocation, an infinite loop, a file that fills a disk.
ADDRESS_SPACE_BYTES = 2 * 1024 * 1024 * 1024
CPU_SECONDS = 1800
FILE_SIZE_BYTES = 64 * 1024 * 1024
OPEN_FILES = 64
#: Handed to the side process, which applies them to itself before it imports
#: the candidate. Lowering a limit is permanent for a process, so a candidate
#: cannot raise them back, and nothing in the parent has to run between fork
#: and exec to put them in force.
LIMITS = {"RLIMIT_AS": ADDRESS_SPACE_BYTES, "RLIMIT_CPU": CPU_SECONDS,
          "RLIMIT_FSIZE": FILE_SIZE_BYTES, "RLIMIT_NOFILE": OPEN_FILES,
          "RLIMIT_CORE": 0}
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
    "candidate_bridge", "candidate_sidecar",
    "release_receipt", "rice_score", "atc_score", "score.json", "per_case",
    "expected_tool_actions", "required_answer_facts", "state_assertions",
    "final_success_conditions", "goal_criteria", "capability_assertions",
    "cases/tool_free", "cases/tool_augmented", "mubench", "experiments.",
)

#: Set by the overlay before the adapter is built, so a failure can be charged
#: to the case it happened in rather than to the whole track. Per thread,
#: because the episode runner takes a ``workers`` option: a module global here
#: would charge one episode's candidate failure to another episode's case the
#: first time two of them were in flight, and charging the wrong case a zero
#: is the one outcome ``candidate_failures`` refuses outright.
_CASE = threading.local()


class CandidateProtocolError(RuntimeError):
    """The candidate's own code failed: crashed, timed out or broke the shape.

    This is not a model failure and not a malformed frame from the model --
    those are ordinary ``tool_protocol_error`` events the benchmark already
    understands. This is the submitted module failing to be the interface, and
    it is charged to the case it happened in.
    """


def bind_case(case_id):
    """Name the case this thread's next episode is about to run."""
    _CASE.id = str(case_id)


def record_failure(reason):
    """Append one line to the file the runner reads when it scores.

    A candidate failure must cost the case its score and must not quietly
    shrink the denominator, so the fact is written where the scorer looks
    rather than only into a log.
    """
    path = os.environ.get("MULTIVAC_CANDIDATE_HARNESS_ERRORS")
    if not path:
        return
    # The reason is the candidate's own exception text, and this file is read
    # into per_case.json, which the compute transport collects in full. It
    # cannot reach the Agent today -- this package's feedback is aggregate --
    # but it is 500 characters the submission chooses, so it arrives as one
    # line of printable text and not as whatever it wanted to write.
    reason = " ".join(str(reason).split())
    reason = "".join(ch for ch in reason if " " <= ch <= "~")[:500]
    line = json.dumps({"case_id": getattr(_CASE, "id", None), "reason": reason,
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


#: Where the runner writes the denied roots for the process that builds the
#: Bridge.
DENIED_ROOTS_ENV = "MULTIVAC_TOOL_PROTOCOL_DENIED_ROOTS"


def denied_roots_from_env(environ):
    """The denied roots as the runner wrote them: a JSON array, not a joined string.

    It used to be one string joined on ``os.pathsep`` and split again on the
    way in, so a run directory whose name held a colon would have become two
    paths -- each then mounted, or refused, as if it were a directory, which
    the mask script turns into a side process that never starts. Nothing the
    platform generates carries one today, which is what made it an assumption
    rather than a defect.

    The decoding is here, beside the mask it describes, and not in the fixed
    transport that calls it: that file decodes no JSON at all, by design and
    by a test, because every decision about reading model output moved behind
    the candidate interface.
    """
    return [p for p in json.loads(environ.get(DENIED_ROOTS_ENV) or "[]") if p]


#: Where the runner writes the cover probes for the process that builds the Bridge.
COVER_PROBES_ENV = "MULTIVAC_TOOL_PROTOCOL_COVER_PROBES"


def cover_probes_from_env(environ):
    """The cover probes as the runner wrote them: decoded here so the transport decodes no JSON."""
    return list(json.loads(environ.get(COVER_PROBES_ENV) or "[]"))


# ----------------------------------------------------------------- the read cover
#: The name of the one mechanism there is. It is recorded rather than assumed
#: because there used to be another one (four namespaces entered with
#: ``unshare``) that this deployment cannot grant an evaluation worker, and a
#: record that says only "covered" could not tell the two apart.
COVER_MECHANISM = "landlock"
PERMISSION_DENIED_ERRORS = frozenset({
    "errno %d" % errno.EACCES,
    "errno %d" % errno.EPERM,
})


#: Fallback path to ``multivac_rsi/compute/process_boundary.py`` when
#: an upstream episode subprocess overwrites ``PYTHONPATH`` (e.g. mubench).
PROCESS_BOUNDARY_ENV = "MULTIVAC_PROCESS_BOUNDARY_MODULE"


def _load_process_boundary_from_env(import_error):
    """Load ``process_boundary`` from ``PROCESS_BOUNDARY_ENV`` after ImportError."""
    raw = os.environ.get(PROCESS_BOUNDARY_ENV)
    if not raw:
        return None, type(import_error).__name__ + ": " + str(import_error)[:200]
    if "\0" in raw:
        return None, "%s must be a valid absolute file path" % PROCESS_BOUNDARY_ENV
    candidate = Path(raw)
    if not candidate.is_absolute():
        return None, "%s must be an absolute path, got %r" % (PROCESS_BOUNDARY_ENV, raw[:200])
    if not candidate.is_file():
        return None, "%s must point to an existing regular file: %s" % (PROCESS_BOUNDARY_ENV, raw[:200])
    try:
        spec = importlib.util.spec_from_file_location("multivac_rsi_process_boundary", str(candidate))
        if spec is None or spec.loader is None:
            return None, "%s could not build module spec for %s" % (PROCESS_BOUNDARY_ENV, raw[:200])
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    except Exception as refused:
        return None, type(refused).__name__ + ": " + str(refused)[:200]
    return module, None


def _launcher():
    """The platform's trusted launcher, or why this host has none.

    Imported here and not at module import time so that a package loaded
    outside a platform runtime still parses: the absence is a refusal with a
    sentence in it, not an ImportError in somebody's traceback.
    """
    try:
        from multivac_rsi.compute import process_boundary
    except ImportError as import_error:
        process_boundary, env_refusal = _load_process_boundary_from_env(import_error)
        if process_boundary is None:
            return None, env_refusal
    except Exception as refused:  # pragma: no cover - platform runtime always has it
        return None, type(refused).__name__ + ": " + str(refused)[:200]
    if not hasattr(process_boundary, "tighten_argv"):
        return None, ("this platform runtime's process boundary cannot be tightened for a "
                      "child; the evaluation needs one with tighten_argv")
    return process_boundary, None


def process_boundary_module_path():
    """Resolved file path for ``process_boundary``, or None if unavailable."""
    boundary, _ = _launcher()
    if boundary is None:
        return None
    module_file = getattr(boundary, "__file__", None)
    if not module_file:
        return None
    return str(Path(module_file).resolve())


def cover_argv(writable_roots):
    """The command line that puts a child inside the cover, or a refusal.

    An **allow list**: the child may read this runtime's own files, the two
    devices the launcher adds and the roots named here, and nothing else --
    so the case tree, the scored evidence and every other attempt of this run
    are denied by not being named, their file names included. Which is why
    this function hands over no deny list at all: there is nothing to keep
    complete, and nothing walks a directory another episode is writing.
    """
    boundary, missing = _launcher()
    if boundary is None:
        raise CandidateProtocolError(missing)
    return boundary.tighten_argv([], [str(root) for root in writable_roots])


def cover_probe():
    """Can this host confine a child at all, and what did it say if not?

    Shaped like the probe it replaces -- an attempt plus the refusal's own
    words -- and it is one launch of the real launcher on a throwaway pair of
    roots, so what it answers is what the side process will meet. The
    launcher's exit code separates the two refusals that must not be
    conflated: a kernel with no Landlock (nothing can be confined here, and an
    evaluation that requires a cover has to refuse) from a policy this package
    got wrong (a defect to fix, not a host to give up on).
    """
    boundary, missing = _launcher()
    if boundary is None:
        return {"ok": False, "mechanism": COVER_MECHANISM, "returncode": None,
                "available": False, "refusal": missing}
    scratch = tempfile.mkdtemp(prefix="mu-cover-probe-")
    try:
        writable = Path(scratch) / "sandbox"
        writable.mkdir()
        argv = boundary.tighten_argv([], [str(writable)])
        done = subprocess.run(argv + [sys.executable, "-I", "-S", "-c", "pass"],
                              cwd=str(writable), stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=60)
        text = (done.stderr or b"").decode("utf-8", "replace").strip()
        unavailable = done.returncode == getattr(boundary, "EXIT_NO_LANDLOCK", 126)
        return {"ok": done.returncode == 0, "mechanism": COVER_MECHANISM,
                "returncode": done.returncode, "available": not unavailable,
                "refusal": text[-400:]}
    except (OSError, subprocess.SubprocessError) as refused:
        # Including the timeout: a probe that hangs is not a cover, and the
        # exception type is the only thing said about it.
        return {"ok": False, "mechanism": COVER_MECHANISM, "returncode": None,
                "available": False, "refusal": type(refused).__name__ + ": " + str(refused)[:200]}
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


def cover_available():
    """The question the side process is launched on; one implementation."""
    return cover_probe()["ok"]


def close_own_environment():
    """Make this process undumpable, and measure that it stayed undumpable.

    ``/proc/<pid>/environ`` of the process that launches the side process
    holds the addresses and key-file paths of the services around it, and no
    filesystem right can deny it: it is not denied by path but by whether the
    reader may ptrace the target. One ``prctl(PR_SET_DUMPABLE, 0)`` closes
    environ, maps and cwd to a capability-less child -- measured on
    2026-11-29: errno 13 for all three, while ``cmdline`` and ``status`` stay
    readable, which is why both are named as residue.

    It is this process, not the evaluation's top-level one: the side process's
    parent is whoever builds the Bridge, which is the upstream run. Dumpable
    is reset on exec, so a service started afterwards is unaffected -- the
    switch protects this process's own ``/proc`` entry and nothing else.

    Once set to 0, dumpable is never toggled back to 1 (doing so is
    process-wide and racy across concurrent threads); failure to set or
    verify ``PR_GET_DUMPABLE == 0`` fails closed.
    """
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(4, 0, 0, 0, 0) != 0:  # PR_SET_DUMPABLE
        return {"closed": False, "pid": None,
                "reason": "prctl(PR_SET_DUMPABLE) failed, errno=%d" % ctypes.get_errno()}
    if libc.prctl(3, 0, 0, 0, 0) != 0:  # PR_GET_DUMPABLE
        return {"closed": False, "pid": None,
                "reason": "prctl(PR_GET_DUMPABLE) did not confirm dumpable=0"}
    return {"closed": True, "pid": os.getpid(), "reason": ""}


class Bridge:
    """The only way to reach a tool protocol, the package's default included."""

    def __init__(self, module_path, *, sandbox, sidecar, denied_roots=(),
                 call_timeout_s=CALL_TIMEOUT_S, cover=None, require_cover=True,
                 deny_listing=True, cover_probes=(), parent_environ=None,
                 failure_journal=None):
        self.module_path = Path(module_path).resolve()
        self.sandbox = Path(sandbox).resolve()
        self.sidecar = Path(sidecar).resolve()
        self.denied_roots = [str(Path(p).resolve()) for p in denied_roots]
        # A denied root over an ancestor of the sandbox would hide the
        # candidate file and the sidecar from the process that has to load
        # them, and the failure reads as "the protocol would not start"
        # rather than as the configuration mistake it is. The launcher
        # refuses the same overlap with a message of its own; this one names
        # which of the two directories is the problem.
        for denied in self.denied_roots:
            if self.sandbox == Path(denied) or Path(denied) in self.sandbox.parents:
                raise CandidateProtocolError(
                    "a denied directory (%s) holds the sandbox the candidate is loaded from"
                    % denied)
        self.call_timeout_s = float(call_timeout_s)
        self.module_sha256 = digest(self.module_path)
        self.deny_listing = bool(deny_listing)
        #: The journal the trusted parent appends candidate failures to
        #: (``record_failure``). The side process must NOT be able to write or
        #: tamper with it or its parent directory, so ``writable_roots`` stays
        #: strictly ``[self.sandbox]`` and ``write:journal`` is probed as a
        #: must-be-denied target.
        self.failure_journal = None if failure_journal is None else Path(failure_journal).resolve()
        self.writable_roots = [self.sandbox]
        #: One existing file per denied root, so the side process can measure
        #: the cover on something real. A root with nothing to read cannot be
        #: measured, and an unmeasurable cover is refused rather than assumed.
        self.cover_probes = [[str(label), str(Path(root).resolve()),
                              None if path is None else str(Path(path).resolve())]
                             for label, root, path in cover_probes]
        #: The pid whose environment must be unreadable from inside. Set by
        #: ``start`` once this process has made itself undumpable, so ``None``
        #: means that half was not applied and the receipt says so. A caller
        #: may pass one to measure without the switch.
        self.parent_environ = None if parent_environ is None else int(parent_environ)
        self.environ_closure = {"closed": False, "pid": None, "reason": "not attempted yet"}
        # A test may hand a verdict instead of paying for the probe; anything
        # that is not a mapping is read as that verdict and nothing else.
        if cover is None:
            self.cover = cover_probe()
        elif isinstance(cover, dict):
            self.cover = dict(cover)
        else:
            self.cover = {"ok": bool(cover), "mechanism": COVER_MECHANISM, "returncode": None,
                          "available": bool(cover), "refusal": "" if cover else "declared unavailable"}
        self.require_cover = bool(require_cover)
        self.covered = False
        self.cover_measured = {}
        self.cover_reachable = []
        self.calls = {name: 0 for name in FUNCTIONS}
        self.failures = 0
        self.starts = 0
        self._sequence = 0
        self._process = None
        self._pending = b""
        self._selector = None
        self._stderr = None

    # ---- lifecycle
    def _probe_request(self):
        """What the side process is asked to measure about its own cover.

        Both halves. The reads and parent-journal writes that must be refused,
        and the sandbox writes that must work: an allow list that is too tight
        inside the sandbox is wrong, and one that lets the sidecar write the
        parent's failure journal is a hole.
        """
        writable = [["write:sandbox", str(self.sandbox / "cover-probe.tmp")]]
        denied_writable = []
        if self.failure_journal is not None:
            denied_writable.append(["write:journal", str(self.failure_journal)])
        return {"files": [[label, path] for label, _, path in self.cover_probes if path],
                "listings": [[label, root] for label, root, _ in self.cover_probes],
                "writable": writable,
                "denied_writable": denied_writable,
                "parent_environ": self.parent_environ}

    def _argv(self, covered):
        inner = [sys.executable, "-I", "-S", str(self.sandbox / self.sidecar.name),
                 str(self.sandbox / self.module_path.name), json.dumps(LIMITS),
                 json.dumps(self._probe_request())]
        if covered:
            # The launcher installs the rules in the child and execs this,
            # so nothing of ours is open when the candidate is reached: it
            # closes every descriptor above the standard three itself.
            return cover_argv(self.writable_roots) + inner
        return inner

    def start(self):
        """Materialize the sandbox and bring the side process up.

        A cover this host refuses is a refusal, not a downgrade: it is the
        layer that stops a hard-coded absolute path, so without it the claim
        this interface exists to make is not true. A run that knows its host
        cannot provide one passes ``require_cover=False``, and then the weaker
        isolation is in the receipt and in the fingerprint rather than in
        nobody's notes.

        The cover is then measured from inside before any candidate call is
        made, and a reachable case file, a listable root or a readable parent
        environment ends the evaluation here.
        """
        self.sandbox.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(self.sidecar, self.sandbox / self.sidecar.name)
        shutil.copyfile(self.module_path, self.sandbox / self.module_path.name)
        if self.failure_journal is not None and not self.failure_journal.exists():
            self.failure_journal.parent.mkdir(parents=True, exist_ok=True)
            self.failure_journal.open("a", encoding="utf-8").close()
        if self.parent_environ is None:
            self.environ_closure = close_own_environment()
            self.parent_environ = self.environ_closure["pid"]
        if self.require_cover and not self.parent_environ:
            raise CandidateProtocolError(
                "this process could not close its own environment to the side process (%s), "
                "so a candidate tool protocol could read the services' addresses and key "
                "paths out of /proc; declare require_side_process_cover false to measure anyway"
                % (self.environ_closure.get("reason") or "no reason given"))
        want_cover = bool(self.cover.get("ok") and self.denied_roots)
        # Nothing to deny is not a weaker isolation, it is none: the cover is
        # only built on the denied path, so a plumbing mistake that left the
        # list empty would run the candidate with the run tree readable while
        # the receipt still said sidecar.
        if self.require_cover and not self.denied_roots:
            raise CandidateProtocolError(
                "no directory to deny: the runner names the case tree and the scored "
                "evidence, and without them the side process reads what the evaluation "
                "reads; declare require_side_process_cover false to measure anyway")
        if self.require_cover and self.denied_roots and not self.cover.get("ok"):
            raise CandidateProtocolError(
                ("this host cannot confine a child process, so a candidate tool protocol "
                 "could read a case through a hard-coded path: %s; declare "
                 "require_side_process_cover false to measure anyway"
                 if not self.cover.get("available") else
                 "the cover this evaluation asked for was refused: %s")
                % (self.cover.get("refusal") or "no reason given"))
        if self.require_cover and (
                not self.cover_probes
                or any(path is None for _, _, path in self.cover_probes)
                or bool(set(self.denied_roots) - {root for _, root, _ in self.cover_probes})):
            raise CandidateProtocolError(
                "the cover cannot be measured: the runner found no existing file under every "
                "denied root to read from inside it, and a cover nobody measured is not "
                "one this evaluation will claim; declare require_side_process_cover false "
                "to measure anyway")
        try:
            self._launch(want_cover)
        except CandidateProtocolError:
            if not want_cover:
                raise
            if self.require_cover:
                raise
            self._kill()
            self._launch(False)
        return self

    def _judge_cover(self, report):
        """Read the side process's own measurement, and refuse a cover that is not one."""
        self.cover_measured = {name: value for name, value in (report or {}).items()}
        expected = [label for label, _, path in self.cover_probes if path]
        if self.deny_listing:
            expected += ["listing:" + label for label, _, _ in self.cover_probes]
        if self.parent_environ:
            expected.append("parent_environ")
        if self.failure_journal is not None:
            expected.append("write:journal")
        must_work = ["write:sandbox"]
        unmeasured = [name for name in expected + must_work if name not in self.cover_measured]
        self.cover_reachable = sorted(name for name in expected
                                      if self.cover_measured.get(name) == "ok")
        non_permission = sorted(
            name for name in expected
            if name in self.cover_measured
            and self.cover_measured.get(name) != "ok"
            and self.cover_measured.get(name) not in PERMISSION_DENIED_ERRORS)
        #: The other half: what the side process must be able to do inside its
        #: sandbox and could not.
        self.cover_denied_to_itself = sorted(
            name for name in must_work if self.cover_measured.get(name) != "ok")
        # Written where a failed evaluation still carries it out of the lease:
        # the receipt travels with a finished case, and the measurement has to
        # survive a case that never finishes. Never raises -- a record that
        # cannot be written is not a reason to fail an evaluation that is
        # otherwise covered, and the receipt still has it.
        record = os.environ.get("MULTIVAC_TOOL_PROTOCOL_COVER_RECORD")
        if record and self.starts == 1:
            try:
                Path(record).write_text(json.dumps(
                    {"covered": self.covered, "mechanism": self.cover.get("mechanism"),
                     "deny_listing": self.deny_listing,
                     "parent_environ_closed": bool(self.parent_environ),
                     "measured": self.cover_measured, "reachable": self.cover_reachable,
                     "cover_denied_to_itself": self.cover_denied_to_itself,
                     "non_permission": non_permission,
                     "unmeasured": unmeasured}, sort_keys=True), encoding="utf-8")
            except OSError:
                pass
        if not self.require_cover:
            return
        if unmeasured:
            raise CandidateProtocolError(
                "the side process did not report on %s, so this cover is unmeasured"
                % ", ".join(unmeasured[:4]))
        if self.cover_reachable:
            raise CandidateProtocolError(
                "the side process reached what the cover had to deny (%s), so the "
                "isolation this evaluation would claim is not there"
                % ", ".join(self.cover_reachable[:4]))
        if non_permission:
            raise CandidateProtocolError(
                "the cover probe did not observe a permission refusal on %s (%s), "
                "so the isolation this evaluation would claim is not proven"
                % (", ".join(non_permission[:4]),
                   ", ".join("%s=%s" % (name, self.cover_measured[name]) for name in non_permission[:4])))
        if self.cover_denied_to_itself:
            raise CandidateProtocolError(
                "the cover also denied the side process what it must be able to write "
                "in its sandbox (%s)"
                % ", ".join(self.cover_denied_to_itself))

    def _launch(self, masked):
        # A scrubbed environment: nothing naming the upstream tree, no
        # PYTHONPATH, no PROCESS_BOUNDARY_ENV, no proxy or credential variables.
        environment = {"PATH": "/usr/bin:/bin", "LC_ALL": "C.UTF-8",
                       "PYTHONDONTWRITEBYTECODE": "1", "HOME": str(self.sandbox)}
        self._stderr = (self.sandbox / "sidecar.err").open("ab")
        self._process = subprocess.Popen(
            self._argv(masked), cwd=str(self.sandbox), env=environment,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self._stderr,
            close_fds=CLOSE_INHERITED_FDS,
            # Its own process group: a timeout ends the side process and any
            # child it may have started. No
            # ``preexec_fn``: it is documented as unsafe in a process that has
            # threads, one of these is started per episode, and the episode
            # runner takes a ``workers`` option. The side process applies the
            # limits to itself instead, before it imports the candidate.
            start_new_session=True)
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
        self.covered = masked
        self._judge_cover(hello.get("cover"))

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
                "covered": self.covered,
                "cover_mechanism": self.cover.get("mechanism") if self.covered else None,
                "cover_required": self.require_cover,
                "deny_listing": self.deny_listing if self.covered else False,
                "denied_roots": len(self.denied_roots) if self.covered else 0,
                "parent_environ_closed": bool(self.parent_environ),
                "parent_environ_refusal": (self.environ_closure.get("reason") or "")[:200],
                "network": "open",
                "cover_measured": dict(self.cover_measured),
                "cover_reachable": list(self.cover_reachable),
                "cover_denied_to_itself": list(self.cover_denied_to_itself),
                "writable_roots": len(self.writable_roots),
                "cover_refusal": (self.cover.get("refusal") or "")[:400] if not self.covered else "",
                "call_timeout_s": self.call_timeout_s,
                "calls": dict(self.calls), "failures": self.failures,
                "process_starts": self.starts}


def load(module_path, *, sandbox, sidecar, denied_roots=(), call_timeout_s=CALL_TIMEOUT_S,
         gate=True, cover=None, require_cover=True, deny_listing=True, cover_probes=(),
         parent_environ=None, failure_journal=None):
    """Load a tool protocol -- the package default or a candidate -- and run it.

    ``gate`` turns the static check off. Only the isolation test passes false:
    it has to, because a test that lets the static check refuse the malicious
    module proves the static check and says nothing about the isolation.
    """
    module_path = Path(module_path)
    if gate:
        static_check(module_path.read_text(encoding="utf-8"),
                     where="candidate tool protocol " + module_path.name)
    return Bridge(module_path, sandbox=sandbox, sidecar=sidecar, denied_roots=denied_roots,
                  call_timeout_s=call_timeout_s, cover=cover, require_cover=require_cover,
                  deny_listing=deny_listing, cover_probes=cover_probes,
                  parent_environ=parent_environ, failure_journal=failure_journal).start()
