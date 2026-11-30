"""The process the candidate tool protocol runs in. Fixed; not a candidate file.

It is started by ``candidate_bridge`` with a scrubbed environment, a working
directory holding nothing but the candidate module, and -- where the kernel
allows it -- a Landlock allow-list domain granting only its sandbox, this
runtime and standard devices. It speaks one JSON object per line on stdin and stdout and
imports exactly one file: the candidate module named on its command line.

Nothing here reaches back into the evaluation. That is the point: the three
functions are a pure function of the public conversation, so the process that
runs them needs nothing else, and what it cannot reach it cannot report.
"""
import importlib.util
import json
import os
import resource
import sys
import traceback

INTERFACE_VERSION = "mu-bench.tool-protocol.v1"
FUNCTIONS = ("instructions", "parse", "format_result")


def bound(limits):
    """Lower this process's own limits before the candidate module is imported.

    The parent used to do this between fork and exec, which CPython documents
    as unsafe in a process that has threads -- and the episode runner takes a
    ``workers`` option. Here there is no such question: this process is this
    process, the limits are in force before the candidate is imported, and a
    limit once lowered cannot be raised again, so the candidate cannot undo
    them. A name this build of Python does not have is skipped rather than
    refused: the lease's own container is the outer bound either way.
    """
    for name, value in sorted(limits.items()):
        which = getattr(resource, name, None)
        if which is None:
            continue
        soft, hard = resource.getrlimit(which)
        ceiling = value if hard == resource.RLIM_INFINITY else min(value, hard)
        resource.setrlimit(which, (ceiling, ceiling))


def load(path):
    spec = importlib.util.spec_from_file_location("mu_candidate_tool_protocol", path)
    if spec is None or spec.loader is None:
        raise ImportError("candidate tool protocol module cannot be loaded")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    missing = [name for name in FUNCTIONS if not callable(getattr(module, name, None))]
    if missing:
        raise TypeError("candidate tool protocol is missing: " + ", ".join(missing))
    return module


def answer(stream, body):
    stream.write(json.dumps(body, allow_nan=False) + "\n")
    stream.flush()


def serve(module, lines, out):
    for line in lines:
        line = line.strip()
        if not line:
            continue
        request = json.loads(line)
        call = request.get("call")
        if call == "shutdown":
            return
        try:
            if call == "instructions":
                value = module.instructions(request["system_prompt"], request["tools"])
                answer(out, {"ok": True, "value": value})
            elif call == "parse":
                events, state = module.parse(request["delta_text"], request["state"])
                answer(out, {"ok": True, "events": events, "state": state})
            elif call == "format_result":
                value = module.format_result(request["call_id"], request["result"],
                                             request["is_error"])
                answer(out, {"ok": True, "value": value})
            else:
                raise TypeError("unknown call: " + repr(call))
        except BaseException:  # the candidate's failure is data, not this process's crash
            answer(out, {"ok": False, "error": traceback.format_exc(limit=4)[-2000:]})


def cover_report(request):
    """What this process can really read, measured from inside its own cover.

    The fixed side asks for one existing file per denied root, the roots
    themselves for listing, and the parent's environment. Each answer is
    either ``ok`` -- which means the cover is not there, whatever any
    mechanism claimed -- or the errno that refused it. Measured here and not
    in the parent, because the parent is not inside the cover.

    It runs before the candidate module is imported, so nothing the candidate
    does at import time can stand between this measurement and the truth.
    """
    report = {}
    for label, path in (request.get("files") or []):
        try:
            with open(path, "rb") as stream:
                stream.read(1)
            report[label] = "ok"
        except OSError as refused:
            report[label] = "errno %d" % (refused.errno or 0)
    for label, path in (request.get("listings") or []):
        try:
            os.listdir(path)
            report["listing:" + label] = "ok"
        except OSError as refused:
            report["listing:" + label] = "errno %d" % (refused.errno or 0)
    for label, path in (request.get("writable") or []):
        try:
            with open(path, "ab") as stream:
                stream.write(b"")
            report[label] = "ok"
        except OSError as refused:
            report[label] = "errno %d" % (refused.errno or 0)
    for label, path in (request.get("denied_writable") or []):
        # Open without O_CREAT or writing: probes write access on the parent's
        # failure journal without ever creating or altering it.
        try:
            fd = os.open(path, os.O_WRONLY | os.O_APPEND)
            os.close(fd)
            report[label] = "ok"
        except OSError as refused:
            report[label] = "errno %d" % (refused.errno or 0)
    parent = request.get("parent_environ")
    if parent:
        try:
            with open("/proc/%d/environ" % int(parent), "rb") as stream:
                stream.read(1)
            report["parent_environ"] = "ok"
        except OSError as refused:
            report["parent_environ"] = "errno %d" % (refused.errno or 0)
    return report


def main(argv):
    cover = {}
    try:
        bound(json.loads(argv[2]))
        if len(argv) > 3:
            cover = cover_report(json.loads(argv[3]))
        module = load(argv[1])
    except BaseException:
        answer(sys.stdout, {"ready": False, "cover": cover,
                            "error": traceback.format_exc(limit=4)[-2000:]})
        return 1
    answer(sys.stdout, {"ready": True, "interface_version": INTERFACE_VERSION,
                        "cover": cover})
    serve(module, sys.stdin, sys.stdout)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
