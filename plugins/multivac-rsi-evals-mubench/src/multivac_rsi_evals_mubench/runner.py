"""Trusted lease-side runner. No platform installation in the model venv needed."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import importlib.machinery
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import runpy
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from urllib.parse import urlsplit
import wave

from multivac_rsi import outcome_classes
from multivac_rsi.run_takeover import OWNER_FILE

REVISION = "920cb49d016aca727f4c6fe24fe17f82a8bcdf99"


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


@contextmanager
def phase(run_dir, name):
    """One line in ``phases.jsonl`` per span of this evaluation's own work.

    The card's time is not the same thing as the card's work: an evaluation
    lease copies the upstream tree, hydrates a full checkpoint and loads the
    model before a single case runs, and those spans hold a GPU without using
    one. A power trace alone cannot say which span it is looking at, so the
    spans are written here and joined to the trace by timestamp.
    """
    begin = time.time()
    try:
        yield
    finally:
        end = time.time()
        line = json.dumps({"phase": name, "begin": begin, "end": end,
                           "seconds": round(end - begin, 3)}, allow_nan=False)
        with (Path(run_dir) / "phases.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(line + "\n")


def secret_values(env, **minted):
    """Every value this lease holds that must not reach a log tail.

    Enumerated at the producer -- the environment the services are given,
    which is ``dict(os.environ, ...)`` -- rather than from a list of the names
    somebody remembered: a token added to that environment later is covered
    here without anybody noticing it has to be. The two keys this evaluation
    mints for its own services are passed in, because they exist only in
    memory and in files it chmods to 0600.
    """
    out = {}
    for name, value in env.items():
        if not isinstance(value, str) or len(value) < 8:
            continue
        if any(word in name.upper() for word in ("KEY", "TOKEN", "SECRET", "PASSWORD")):
            out[name] = value
    out.update({name: value for name, value in minted.items() if value})
    return out


def isolation_record(cover, harness):
    """What this evaluation says about its own cover, written by one producer.

    One producer, because this record has two readers that must not drift
    apart: the file an evaluation writes before its first case, and
    ``lease_work_so_far``, which carries the fields that answer "was the cover
    applied" out of a failed lease. ``ISOLATION_ANSWER`` names those fields,
    and a test asserts they are keys of what this returns -- so renaming one
    here breaks the test rather than silently emptying the answer.
    """
    return {"cover": cover,
            "denied_roots": harness["denied_roots"],
            "require_cover": harness["require_cover"],
            "cover_available": harness["cover_available"],
            "cover_mechanism": harness["cover_mechanism"],
            "deny_listing": harness["deny_listing"],
            "landlock_abi": harness["landlock_abi"],
            "cover_refusal": harness["cover_refusal"]}


#: The fields of ``isolation.json`` that answer "was this evaluation's cover
#: applied, and if not what did the kernel say". Everything else in the record
#: is longer and says less.
ISOLATION_ANSWER = ("cover", "require_cover", "cover_available", "cover_mechanism",
                    "landlock_abi", "cover_refusal")
#: Per-part bounds, and the whole record's. ``lease_failure_causes`` keeps 400
#: and this keeps 500, so both fit inside the last 1000 characters
#: ``evaluation_runtime.score`` keeps and neither is cut by the other.
PHASES_TAIL = 120
#: The kernel's own sentence, cut on its own field so the part stays parseable.
REFUSAL_CHARS = 140
#: What a scrubbed value leaves behind, and the only thing a cut may strip.
MARKER_PREFIX = "<redacted:"
CANDIDATE_ERRORS_LIMIT = 140
ISOLATION_LIMIT = 300
RECORD_LIMIT = 500


def lease_work_so_far(run_dir, secrets, errors_path=None):
    """The spans and the episodes this evaluation finished before it failed.

    The same loss as the logs, and the measurement this configuration exists
    to take: ``phases.jsonl`` says how long the copy, the hydration and each
    subset's episodes took, and the episodes directory says how many cases
    actually finished. Both are under the worker's run directory, so both go
    with the lease when there is no receipt. A failed round still answers
    "how long does a case take" if the failure carries them.

    Scrubbed like the log tails, and for a reason that arrived with the third
    item: ``isolation.json`` carries ``cover_refusal``, which is the trusted
    launcher's own stderr -- text from outside this module. Two of the three are this
    module's own words (a phase name, a case id); one is not, and a record
    that is scrubbed only where somebody remembered to is the shape this
    package has already been wrong about twice.

    Short on purpose. ``evaluation_runtime.score`` keeps **the last 1000
    characters** of the evaluator's output and nothing else -- measured on
    mupilot-20261126h, where the kept text begins mid-word at
    ``rr=subprocess.STDOUT,`` -- so this record goes last in the failure and
    has to fit inside that tail. The logs go in front of it, where being cut
    costs the least.
    """
    def scrub(text):
        """Both forms of every secret replaced: the value, and its escaped form.

        The escaped form matters because this record goes through
        ``json.dumps``, and a value holding a quote or a backslash no longer
        matches itself once it is inside a JSON string.
        """
        for name, value in secrets.items():
            marker = MARKER_PREFIX + name + ">"
            for form in (value, json.dumps(value)[1:-1]):
                if form:
                    text = text.replace(form, marker)
        return text

    def whole_markers(text, cut, tail=False):
        """``cut`` without a redaction marker the cut left half of, and nothing else.

        Half a marker carries no secret -- the value was replaced before the
        cut -- but ``"<redacted:"`` at the end of the kernel's sentence reads
        like part of it, and this field is meant to be read.

        The first version of this dropped everything after the last unclosed
        ``"<"``, whatever it was, and the review of 2026-11-29 ran two real
        shapes through it: ``"unshare: rlimit < required; Operation not
        permitted"`` came out as ``"unshare: rlimit "`` and ``"mount failed:
        <proc> busy, uid<1000 denied"`` as ``"mount failed: <proc> busy,
        uid"``. unshare's own stderr is free text and may hold any of that. So
        this strips only where a marker can have been broken: the text was
        actually shortened, and what is left dangling is a prefix of
        ``MARKER_PREFIX`` or begins with it (or, for a tail cut, starts mid-marker).
        """
        if len(cut) == len(text):
            return cut
        if tail:
            offset = len(text) - len(cut)
            start = text.rfind("<", 0, offset)
            if start != -1 and ">" not in text[start:offset] and text[start:].startswith(MARKER_PREFIX):
                close = cut.find(">")
                if close != -1:
                    return cut[close + 1:]
            return cut
        head, bracket, rest = cut.rpartition("<")
        if bracket and ">" not in rest:
            dangling = "<" + rest
            if MARKER_PREFIX.startswith(dangling) or dangling.startswith(MARKER_PREFIX):
                return head
        return cut

    def kept(text, limit, tail=False):
        """``text`` scrubbed and then cut -- in that order, which is the point.

        A cut taken before the scrub leaves whatever part of a secret falls on
        its own side with nothing left to match. Measured on this function's
        own shape by the review of 2026-11-29: a 43-character token placed
        across ``ISOLATION_LIMIT`` kept thirteen characters standing with no
        marker beside them. So every cut here takes already-scrubbed text, and
        the worst a cut can now do is break a ``<redacted:...>`` marker in
        half. The escaped form is replaced as well, because by this point the
        text has been through ``json.dumps`` and a value with a quote or a
        backslash in it no longer matches itself.
        """
        text = scrub(text)
        return text[-limit:] if tail else text[:limit]

    parts = []
    phases = Path(run_dir) / "phases.jsonl"
    if phases.is_file():
        text = phases.read_text(encoding="utf-8", errors="replace")
        # The pairs rather than the lines: a span line carrying real epoch
        # timestamps is about a hundred characters, so a tail this size held
        # one of them, while the names and their seconds -- which are the
        # measurement -- all fit.
        spans = []
        for line in text.splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if isinstance(row, dict) and "phase" in row:
                spans.append("%s=%s" % (row["phase"], row.get("seconds")))
        parts.append("--- phases.jsonl ---\n"
                     + kept(" ".join(spans) if spans else text, PHASES_TAIL, tail=True))
    episodes = Path(run_dir) / "episodes"
    if episodes.is_dir():
        finished = sorted(entry.name for entry in episodes.iterdir())
        # The count, and not the names: a mu-Bench case id is sixty characters
        # and four of them would take the budget the answer below needs.
        parts.append("--- episodes finished: %d ---" % len(finished))
    candidate_err_file = None
    if errors_path is not None and Path(errors_path).is_file():
        candidate_err_file = Path(errors_path)
    else:
        for candidate_path in (
            Path(run_dir).joinpath("harness", "errors.jsonl"),
            Path(run_dir).joinpath("candidate_failures.jsonl"),
            Path(run_dir).joinpath("errors.jsonl"),
        ):
            if candidate_path.is_file():
                candidate_err_file = candidate_path
                break
    if candidate_err_file is not None:
        err_text = candidate_err_file.read_text(encoding="utf-8", errors="replace")
        seen_errors = []
        seen_keys = set()
        for raw_line in reversed(err_text.splitlines()):
            raw_line = raw_line.strip()
            if not raw_line:
                continue
            try:
                err_row = json.loads(raw_line)
            except ValueError:
                err_row = None
            if isinstance(err_row, dict) and err_row.get("reason"):
                reason_s = scrub(" ".join(str(err_row["reason"]).split()))
                case_id = scrub(" ".join(str(err_row.get("case_id") or "").split()))
                entry = "%s: %s" % (case_id, reason_s) if case_id and len(case_id) <= 24 else reason_s
                dedup_key = reason_s
            else:
                entry = scrub(" ".join(raw_line.split()))
                dedup_key = entry
            if dedup_key not in seen_keys:
                seen_keys.add(dedup_key)
                seen_errors.append(entry)
                if len(seen_errors) >= 2:
                    break
        if seen_errors:
            seen_errors.reverse()
            snippet = seen_errors[-1]
            if len(seen_errors) >= 2 and len(seen_errors[0]) + 1 + len(seen_errors[-1]) <= CANDIDATE_ERRORS_LIMIT:
                snippet = seen_errors[0] + "\n" + seen_errors[-1]
            if len(snippet) > CANDIDATE_ERRORS_LIMIT:
                snippet = whole_markers(snippet, snippet[-CANDIDATE_ERRORS_LIMIT:], tail=True)
            parts.append("--- candidate_errors ---\n" + snippet)
    # Last, and by field rather than by byte. ``isolation_record`` writes
    # ``denied_roots`` in front of the fields that answer whether the cover was
    # applied, so where the answer starts depends on a list this module does
    # not bound. The measured reason for the bound, though, is the pair: with
    # five spans, four case ids and the kernel's own sentence this record came
    # to 943 characters, and ``lease_failure_causes``'s 400 in front of it made
    # 1343 of the 1000 ``evaluation_runtime.score`` keeps -- so the half that
    # named why the cases failed was the half cut off, which is exactly what
    # pilot j came back without.
    isolation = Path(run_dir) / "isolation.json"
    if isolation.is_file():
        text = isolation.read_text(encoding="utf-8", errors="replace")
        try:
            record = json.loads(text)
        except ValueError:
            record = None
        if isinstance(record, dict):
            answer = {key: record[key] for key in ISOLATION_ANSWER if key in record}
            # What the side process measured from inside, folded into the same
            # part so there is one bound and one parseable object rather than
            # two parts competing for the tail. Counted and not spelled out:
            # the only field worth characters here is which of the reads that
            # had to be refused was not, and empty is the answer we want.
            measured = Path(run_dir) / "cover_measured.json"
            if measured.is_file():
                try:
                    inside = json.loads(measured.read_text(encoding="utf-8", errors="replace"))
                except ValueError:
                    inside = None
                if isinstance(inside, dict):
                    answer["cover_measured"] = len(inside.get("measured") or {})
                    answer["cover_reachable"] = list(inside.get("reachable") or [])[:3]
                    answer["cover_unmeasured"] = len(inside.get("unmeasured") or [])
                else:
                    answer["cover_measured"] = "not readable as a record"
            refusal = answer.get("cover_refusal")
            if isinstance(refusal, str):
                # Cut on the field, not on the record: cutting the record left
                # the kernel's sentence readable but the record no longer
                # parseable, and whoever reads a failed lease should be able to
                # load this part rather than eyeball it. Scrubbed first, for
                # the reason ``kept`` gives.
                scrubbed = scrub(refusal)
                answer["cover_refusal"] = whole_markers(scrubbed, scrubbed[-REFUSAL_CHARS:], tail=True)
            text = json.dumps(answer, ensure_ascii=False)
            # The backstop below cuts characters, which would cut the JSON. A
            # sentence that escapes to more than its own length (quotes,
            # backslashes) is shortened on its own field until the record fits,
            # so what arrives still parses.
            while len(text) > ISOLATION_LIMIT and answer.get("cover_refusal"):
                cur = answer["cover_refusal"]
                half = len(cur) // 2
                shorter = cur[-half:] if half else ""
                answer["cover_refusal"] = whole_markers(cur, shorter, tail=True)
                text = json.dumps(answer, ensure_ascii=False)
            answer = text
        else:
            answer = "not readable as a record: " + text
        parts.append("--- isolation.json ---\n" + kept(answer, ISOLATION_LIMIT))
    elif parts:
        # Written before the first case, so once anything else was written its
        # absence is a fact about this evaluation rather than a silence.
        parts.append("--- isolation.json ---\nnot written (this evaluation failed "
                     "before its first case)")
    report = "\n".join(parts) or "(no spans and no episodes were written)"
    # Every part above is already scrubbed, so this last cut cannot uncover a
    # secret either. It keeps the end, because the end is what the platform
    # keeps and the answer is there.
    return report[-RECORD_LIMIT:]


def lease_failure_causes(run_dir, secrets, limit=400):
    """What names why the cases failed, counted and deduplicated, for the message.

    Measured on ``mupilot-20261126j``: upstream exited 1, and what survived the
    platform's 1000-character tail was the end of the episode log -- six
    consecutive lines of ``{"case_id": ..., "status": "technical_error",
    "error_type": "RuntimeError"}`` and a healthy model service. The per-case
    line carries the class of the error and never its message, so the tail said
    that every case failed and nothing about what failed. ``mupilot-20261126h``
    had already failed the same way at almost the same second (1269 s against
    1282 s), with no evidence at all.

    So this reads the same logs for two things the tail cannot be relied on to
    hold: how many cases ended in each ``status``/``error_type`` pair, counted
    over the whole log rather than its last lines, and the distinct lines that
    are not a per-case record and do name an error -- a traceback's last line,
    a refusal, a transport failure. The newest distinct ones come first,
    because the bound cuts the end.
    """
    cause_re = re.compile(r"Error|Exception|refus|timed out|HTTP")
    secret_values_list = [v for v in (secrets.values() if isinstance(secrets, dict) else secrets) if v]

    def scrub_line(line):
        for value in secret_values_list:
            line = line.replace(value, "[scrubbed]")
        return line

    pairs, causes = {}, []
    for log in sorted(Path(run_dir).glob("*.episodes.log")):
        try:
            text = log.read_text(encoding="utf-8", errors="replace")
        except OSError as error:
            causes.append("%s unreadable: %s" % (log.name, type(error).__name__))
            continue
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            if line.startswith("{"):
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if isinstance(row, dict) and row.get("status"):
                    key = str(row["status"])
                    if row.get("error_type"):
                        key += "/" + str(row["error_type"])
                    pairs[key] = pairs.get(key, 0) + 1
                continue
            if not cause_re.search(line):
                # A traceback's header names nothing and would take one of the
                # three slots from the line below it, which names the class and
                # the message.
                continue
            line = scrub_line(line)
            if line not in causes:
                causes.append(line)
    for case_log in sorted(Path(run_dir).glob("episodes/**/case.log")):
        try:
            text = case_log.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        matched = [scrub_line(raw.strip()) for raw in text.splitlines()
                   if raw.strip() and cause_re.search(raw)]
        for line in matched[-2:]:
            if line not in causes:
                causes.append(line)
    out = ["cases: " + ", ".join("%d %s" % (count, key) for key, count in
                                sorted(pairs.items(), key=lambda item: -item[1]))] if pairs else []
    out += ["causes: " + " | ".join(line[:160] for line in reversed(causes[-3:]))] if causes else []
    text = "\n".join(out) or "no episode log named a cause"
    for value in secret_values_list:
        text = text.replace(value, "[scrubbed]")
    return text[:limit]


def lease_log_tails(run_dir, secrets, limit=6000, priority_prefix=None):
    """The tails of the logs this evaluation wrote, scrubbed, for its failure.

    Nothing the worker writes under its own run directory leaves the lease
    unless the evaluation produces a receipt. Measured on mupilot-20261126h:
    the upstream command exited 1 after 21 minutes, and what came back was
    ``request.json`` and the runtime -- ``stdout`` was empty, because the
    command's output goes to a log file in the run directory, and that file
    went with the lease. Two hours of waiting for a card bought an exit status
    and no reason.

    So the failure carries the tails itself. Scrubbed by value, not by
    pattern: a log that echoes a service URL with a key in it would otherwise
    put that key in a file on shared storage, which is the one thing this
    evaluation's own isolation exists to prevent.
    """
    parts = []
    logs = sorted(
        Path(run_dir).glob("**/*.log"),
        key=lambda path: (bool(priority_prefix and path.name.startswith(priority_prefix)), path),
    )
    for path in logs:
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError as unreadable:
            parts.append("--- %s unreadable: %s ---" % (path.name, unreadable.strerror))
            continue
        tail = text[-limit:]
        parts.append("--- %s (%d bytes, last %d) ---\n%s" % (path.name, len(text), len(tail), tail))
    report = "\n".join(parts) or "(this evaluation wrote no logs before it failed)"
    for name, value in secrets.items():
        report = report.replace(value, "<redacted:%s>" % name)
    return report


def gate_subset(cases, limit):
    """The first ``limit`` cases of each subset, spread over the domains.

    Deterministic: the catalog own order inside each (subset, domain) group,
    one case taken from each domain in turn until the limit is reached, and the
    result returned in catalog order so the episodes run in the order they
    would have run without a limit. A subset with fewer cases than the limit
    contributes all of them; the receipt per-subset ``case_count`` is what says
    how many were really scored.
    """
    if limit is None:
        return cases
    if type(limit) is not int or limit <= 0:
        raise ValueError("max_cases_per_subset must be a positive integer")
    groups = {}
    for position, case in enumerate(cases):
        groups.setdefault((case["subset"], case["domain"]), []).append((position, case))
    chosen = []
    for subset in dict.fromkeys(case["subset"] for case in cases):
        domains = [key for key in groups if key[0] == subset]
        taken, rank = [], 0
        while len(taken) < limit:
            added = False
            for key in domains:
                if rank < len(groups[key]):
                    taken.append(groups[key][rank])
                    added = True
                    if len(taken) == limit:
                        break
            if not added:
                break
            rank += 1
        chosen.extend(taken)
    return [case for _, case in sorted(chosen, key=lambda item: item[0])]


def load_bridge(path):
    """The fixed side, loaded the way the lease loads every other asset.

    With the loader named rather than guessed from the suffix. The platform
    stages a declared asset at ``assets/<name>``
    (``evaluation_execution.run_worker_evaluation``), so inside a lease this
    path is ``/job/evaluation/assets/candidate_bridge`` with no ``.py`` on it,
    and ``spec_from_file_location`` answers None for a path it cannot classify
    instead of raising. ``module_from_spec(None)`` is then an AttributeError
    about NoneType having no loader.

    That is what ended the first evaluation of this package that ever got a
    card: mupilot-20261126c waited 98 minutes for the GPU, held it 284 s, and
    spent 40 of them reaching this line. Every test passed because a test
    passes the path inside the package, which does end in ``.py``.
    """
    path = Path(path)
    loader = importlib.machinery.SourceFileLoader("mu_candidate_bridge", str(path))
    spec = importlib.util.spec_from_file_location("mu_candidate_bridge", path, loader=loader)
    if spec is None or spec.loader is None:
        raise ImportError("the candidate bridge asset cannot be loaded: " + path.name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def first_file_under(root, limit=4000):
    """One existing regular file under a root, so a cover can be measured on it.

    Bounded, and tolerant: this walks a tree the evaluation is writing, so an
    entry can vanish between the listing and the question. The first file is
    enough. A root with none is not a cover the side process can measure,
    which the caller turns into a refusal rather than into a claim.
    """
    stack, seen = [Path(root)], 0
    while stack:
        current = stack.pop()
        try:
            entries = sorted(current.iterdir())
        except OSError:
            continue
        for entry in entries:
            seen += 1
            if seen > limit:
                return None
            try:
                if entry.is_symlink():
                    continue
                if entry.is_file():
                    return entry
                if entry.is_dir():
                    stack.append(entry)
            except OSError:
                continue
    return None


def _cover_probes(denied_roots):
    probes, used = [], set()
    for index, root in enumerate(denied_roots, start=1):
        base = Path(root).name or ("root-%d" % index)
        label, suffix = base, 2
        while label in used:
            label = "%s-%d" % (base, suffix)
            suffix += 1
        used.add(label)
        found = first_file_under(root)
        probes.append([label, str(root), None if found is None else str(found)])
    return probes


def stage_tool_protocol(candidate, options, root, denied_roots, override, errors):
    """Put exactly one tool protocol module where the episodes will load it.

    The candidate's own ``harness/tool_protocol.py`` if the artifact carries
    one, otherwise the package default -- and the default travels the same
    loader, the same static gate and the same side process, so the original
    arm and a submitted arm differ in which file was staged and in nothing
    else, the cost of the process boundary included.

    ``override`` is the target's ``tool_protocol``, which is how a run reads
    the two surfaces apart. One attempt changes data, weights and the tool
    protocol together, so an arm measured against the pristine arm says only
    that something helped. ``package_default`` measures the same submitted
    weights with the package's own protocol, and the difference between that
    and the submitted arm is the protocol's own contribution. ``candidate``
    says the arm is about a submitted protocol and refuses an artifact that
    carries none, rather than silently measuring the default twice.
    """
    if override not in (None, "candidate", "package_default"):
        raise ValueError("target tool_protocol is 'candidate', 'package_default' or unset")
    bridge = load_bridge(options["candidate_bridge"])
    submitted = Path(candidate) / bridge.CANDIDATE_RELATIVE_PATH
    carried = submitted.is_file() and not submitted.is_symlink()
    if submitted.exists() and not carried:
        raise ValueError("a submitted tool protocol must be a regular file")
    if override == "candidate" and not carried:
        raise ValueError("this arm measures a submitted tool protocol and the artifact carries none")
    from_candidate = carried and override != "package_default"
    source = submitted if from_candidate else Path(options["tool_protocol_default"])
    # Refused, not scored zero: a module outside the declared surface is a
    # submission the contract does not accept, which is a different fact from
    # a module that accepted the contract and then failed.
    bridge.static_check(source.read_text(encoding="utf-8"),
                        where="submitted tool protocol" if from_candidate else "package tool protocol")
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    # Asked once, here, and carried: the side process decides on the same
    # predicate moments later, and ``cover_probe`` is what its own
    # ``cover_available`` returns.
    cover = bridge.cover_probe()
    boundary, _ = bridge._launcher()
    abi = boundary.landlock_abi() if boundary is not None else None
    module, sidecar = root / "tool_protocol.py", root / "candidate_sidecar.py"
    shutil.copyfile(source, module)
    shutil.copyfile(options["candidate_sidecar"], sidecar)
    if options.get("require_mount_mask") is not None:
        raise ValueError("require_mount_mask named a mount namespace this platform cannot "
                         "give an evaluation worker; the option is require_side_process_cover")
    return {"interface_version": bridge.INTERFACE_VERSION, "module": module, "sidecar": sidecar,
            "sandbox": root / "sessions", "denied_roots": [str(p) for p in denied_roots],
            "require_cover": options.get("require_side_process_cover", True),
            # One existing file under each denied root, named here where the
            # tree can still be read, so the side process can measure the
            # cover on something real instead of on the mechanism's word.
            "cover_probes": _cover_probes(denied_roots),
            # The same predicate the side process will decide on, measured here
            # in the lease where it decides it. Not the Bridge's own value --
            # the Bridge is constructed inside the upstream run, out of this
            # process's reach -- so this is the runner asking the same question
            # of the same host moments earlier, and the record says so.
            "cover_available": bool(cover["ok"]),
            "cover_mechanism": cover.get("mechanism"),
            "deny_listing": True,
            # Which Landlock confined it, so a receipt that says "covered"
            # also says by what. Negative is minus the errno that refused.
            "landlock_abi": abi,
            # Empty when the cover is there. When it is not, this is the line
            # that names what the deployment would have to grant, and the only
            # trace an uncovered evaluation leaves of why it was uncovered.
            "cover_refusal": str(cover["refusal"]),
            "from_candidate": from_candidate, "module_sha256": sha(module),
            "source": "candidate" if from_candidate else "package_default",
            "override": override,
            "errors": Path(errors),
            "process_boundary_module": bridge.process_boundary_module_path()}


#: What the controller writes for the run it owns, in the run's own directory.
#: The run root is recognized by it rather than counted to, because counting has
#: been wrong twice: ``run_dir.parent`` stops at ``evaluation_runs`` and
#: ``run_dir.parent.parent`` stops at ``heval``, which still leaves
#: ``control/heldout_fingerprints.json`` outside the cover.
#: The record the controller writes for the run it owns, taken from the module
#: that writes it (``run_takeover.OWNER_FILE``, in its ``__all__``) rather than
#: spelled again here. A copy would have gone stale silently in the one
#: direction that matters: a rename there and this file would stop recognizing
#: the run's own directory, ``run_root_of`` would answer None in a shape that
#: has a run tree, the cover would shrink to this evaluation's directory and
#: the scratch beside it, and the held-out fingerprints would be outside it --
#: with every test here still green, because the tests read this name too.
#: The worker can import it: the runtime is staged beside the assets and
#: ``run_worker_evaluation`` puts it on PYTHONPATH, which the evaluator
#: subprocess inherits (``evaluation_runtime.score`` copies os.environ).
RUN_ROOT_MARKER = Path(OWNER_FILE)


def run_root_of(run_dir):
    """The run's own directory: the nearest ancestor that owns this run.

    Recognized, not derived. The depth from this evaluation's directory is a
    property of the Broker's layout, and the evaluation plugin cannot tell the
    worker either -- the context it prepares the target in carries no host yet
    (``task_setups/configured.py`` assigns ``context.host`` after
    ``prepare_package`` has run, and the package's attempt to read it there
    ended mupilot-20261126e in its first seconds). So the worker asks the
    filesystem the question it can answer: which ancestor holds the record the
    controller writes for the run it owns.

    ``None`` when no ancestor holds that record, which is what a leased
    evaluation looks like and is not a fault. Measured on mupilot-20261126g:
    the worker is given ``root / 'output'`` inside the job it was staged into
    (``evaluation_execution.run_worker_evaluation``), and the only host
    directory the lease mounts is ``rsi_host_root / <platform name>`` at
    ``/workspace/mount_space`` (the rjob backend's ``RSI_MOUNT_DST``, whose
    source is ``rsi_host_root``, which no configuration here points above the
    run's own directory -- eleven of them point it at a child, such as
    ``{run_dir}/container_device``). Nothing enforces that today, which is in
    the debt note rather than in this branch. So in
    a lease there is no run tree above this evaluation's directory at all --
    the fingerprints, the ledger and the trajectory are not in that
    filesystem -- and an unconditional refusal here refused every leased
    evaluation. That is what it did: mupilot-20261126g waited two hours for a
    card and then refused in 39 seconds.

    The walk is over every parent rather than a fixed depth, so the answer is
    a property of the chain and not of a guessed number of levels. What it
    cannot see is a deployment that mounts the run tree somewhere that is not
    an ancestor of this directory; nothing in this module could cover that,
    and the static gate and the sidecar are what stand in front of it.
    """
    run_dir = Path(run_dir).resolve()
    for candidate in [run_dir, *run_dir.parents]:
        if (candidate / RUN_ROOT_MARKER).is_file():
            return candidate
    return None


def isolation_roots(run_dir, scratch, run_root):
    """What the candidate's side process has covered, in the shape this lease has.

    Not this evaluation's directory, not ``evaluation_runs``, and not a count
    of ``.parent``s from either. On the tree a real run builds -- read off
    ``mupilot-20261126c`` rather than assumed -- this evaluation's directory is
    ``<run>/heval/evaluation_runs/<attempt>``, so two levels up is
    ``<run>/heval``, and that still leaves ``<run>/control/heldout_fingerprints.json``
    outside the cover. A candidate that reads that file has the held-out
    instances' own reference values, and then no number this run produces
    means anything.

    Two earlier covers were chosen by naming the directories to hide, and both
    lists were short by one: first the credentials in the scratch tree, then
    the sibling attempts' scored episodes. So this one is chosen by the other
    question -- what does the side process have to be able to read? Its own
    tree: the module, the sidecar, its sandbox and its failure journal, all
    four in the lease's temporary directory. The interpreter and the system
    libraries. Not one path inside the run. ``refuse_masked`` holds that list
    and refuses if the cover reaches any of it, so the cover can be the whole
    run and the forward list is what keeps it honest.

    ``run_root`` comes from :func:`run_root_of`, which recognizes the run's own
    directory by the record the controller writes in it. It is not derived from
    ``run_dir`` by counting, and it is not passed in from the plugin either:
    the context the plugin prepares the target in carries no host yet.

    It is ``None`` in a lease, where there is no run tree above this
    evaluation's directory to cover -- so there the cover is this evaluation's
    own directory and the scratch tree beside it, which is every directory of
    this run's that exists in that filesystem. The wider cover above is for
    the shape where the run tree is there: an evaluation that runs in the
    controller's own process, which is what every test here measures and what
    the review's retrieval read the fingerprints through. Each shape gets the
    cover its own filesystem calls for, rather than one of them getting a
    refusal.

    Every way of being handed a wrong root is still refused here rather than
    measured afterwards -- including a root that does not exist in this lease,
    which would leave the cover measurement pointing at a non-directory.
    """
    run_dir, scratch = Path(run_dir).resolve(), Path(scratch).resolve()
    if run_root is None:
        covers = []
        for path, what in ((run_dir, "own run directory"), (scratch, "scratch tree")):
            if path == path.parent:
                raise RuntimeError(
                    "this evaluation's %s is the filesystem root; a cover over it "
                    "would cover the interpreter the side process runs" % what)
            if not path.is_dir():
                raise RuntimeError(
                    "this evaluation's %s is not a directory in this lease: %s"
                    % (what, path.name))
            covers.append(path)
        # One of them inside the other is one root, not two.
        outer = [p for p in covers if not any(q != p and q in p.parents for q in covers)]
        return tuple(outer)
    # A blank root is not the same answer as there being no run tree above this
    # evaluation. ``run_root_of`` says the second with ``None``; anything else
    # falsy got here from somewhere that does not know what it is saying, and
    # ``Path("")`` is the working directory, which the cover would then cover.
    if not str(run_root).strip():
        raise RuntimeError(
            "the run root given to this evaluation is blank; no run tree to cover "
            "is said with None, and a blank root would cover the working directory")
    root = Path(run_root).resolve()
    if root == root.parent:
        raise RuntimeError(
            "the run root given to this evaluation is the filesystem root; a cover "
            "over it would cover the interpreter the side process runs")
    if not root.is_dir():
        raise RuntimeError(
            "the run root this evaluation was given is not a directory in this lease: " + root.name)
    for path, what in ((run_dir, "own run directory"), (scratch, "scratch tree")):
        if not (path == root or root in path.parents):
            raise RuntimeError(
                "this evaluation's %s is not under the run root it was given, so "
                "that root is the wrong one and the cover would miss this "
                "evaluation entirely" % what)
    return (root,)


def candidate_root(denied_roots):
    """Where the candidate's own tree goes: outside everything covered.

    The side process loads its module *after* the mask is applied, so the one
    directory the mask may not reach is this one -- which is why it cannot
    live under the root above, and why it used to be made beside the
    evaluation's own directory. That put it inside ``evaluation_runs``, among
    the other attempts, and it is the reason the cover could not simply be
    moved up before now. It goes in the lease's own temporary directory
    instead, which is outside the run tree; a deployment that points that at
    the run tree gets a refusal here rather than a side process that cannot
    start.
    """
    root = Path(tempfile.mkdtemp(prefix="mu-cand-")).resolve()
    for denied in denied_roots:
        denied = Path(denied).resolve()
        if root == denied or denied in root.parents:
            raise RuntimeError(
                "the candidate's tree would be made under %s, which the cover denies: "
                "the side process could not load its module. Point the lease's "
                "temporary directory outside the run tree."
                % denied.name)
    return root


def refuse_unmeasured(measured_roots, paths):
    """Refuse when a path this run writes is not one the cover is measured on.

    The cover itself is an allow list, so completeness is no longer the
    question it was: a path nobody named is denied, and this check cannot make
    it more denied. What it keeps is the other thing that list was for -- the
    enumeration of what this evaluation writes, now pointed at the
    *measurement*. Every one of those paths must sit under a root the side
    process is asked to read from inside its cover, or the receipt would say
    "denied" about a tree that does not contain the thing we care about.

    The paths need not exist yet. The measurement is over the roots.
    """
    roots = [Path(p).resolve() for p in measured_roots]
    for path in paths:
        target = Path(path).resolve()
        if not any(target == root or root in target.parents for root in roots):
            # The basename only. This message reaches a log.
            raise RuntimeError(
                "no measured root covers %s, which this evaluation writes; the cover "
                "denies it by not naming it, but nothing would measure that"
                % Path(path).name)


def refuse_unreachable(tree, paths):
    """Refuse when a harness path that must stay outside the denied run tree is not.

    The four paths live in the candidate's own tree outside the denied run
    roots: the module, its sidecar, the sandbox the side process writes, and
    the failure journal written by the trusted parent process.
    """
    tree = Path(tree).resolve()
    for path in paths:
        target = Path(path).resolve()
        if target != tree and tree not in target.parents:
            # Basenames only. This message reaches a log.
            raise RuntimeError(
                "%s is outside the candidate's own tree (%s), which is the only place "
                "the cover lets the side process read and write; it would not start"
                % (target.name, tree.name))


def tool_protocol_env(harness):
    if "process_boundary_module" in harness:
        boundary_module = harness["process_boundary_module"]
    else:
        boundary_module = load_bridge(
            Path(__file__).with_name("candidate_bridge.py")
        ).process_boundary_module_path()
    env = {"MULTIVAC_TOOL_PROTOCOL_REQUIRE_COVER": "1" if harness["require_cover"] else "0",
           "MULTIVAC_TOOL_PROTOCOL_MODULE": str(harness["module"]),
           "MULTIVAC_TOOL_PROTOCOL_SIDECAR": str(harness["sidecar"]),
           "MULTIVAC_TOOL_PROTOCOL_SANDBOX": str(harness["sandbox"]),
           # A list, not one string joined on os.pathsep: a run directory whose
           # name contains a colon would have been split into two paths, and
           # each half denied -- or refused -- as if it were a directory.
           "MULTIVAC_TOOL_PROTOCOL_DENIED_ROOTS":
               json.dumps([str(p) for p in harness["denied_roots"]]),
           "MULTIVAC_TOOL_PROTOCOL_DENY_LISTING": "1" if harness["deny_listing"] else "0",
           # What to measure the cover on, and whose environment must already
           # be closed. The side process is launched inside the upstream run,
           # so these travel by environment like everything else it needs.
           "MULTIVAC_TOOL_PROTOCOL_COVER_PROBES": json.dumps(harness["cover_probes"]),
           "MULTIVAC_TOOL_PROTOCOL_COVER_RECORD": str(harness["cover_record"]),
           "MULTIVAC_CANDIDATE_HARNESS_ERRORS": str(harness["errors"])}
    if boundary_module:
        env["MULTIVAC_PROCESS_BOUNDARY_MODULE"] = str(boundary_module)
    return env


def candidate_failures(path):
    """Which cases the candidate tool protocol failed on.

    A failure with no case against it is refused rather than spread over the
    track: charging the wrong case a zero would be worse than declining the
    measurement, and the only way to get one is for the overlay binding to
    have stopped working, which is a fact about the evaluator.
    """
    path = Path(path)
    if not path.is_file():
        return {}
    failures = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if not row.get("case_id"):
            raise ValueError("a candidate tool protocol failure could not be charged to a case")
        failures.setdefault(row["case_id"], row["reason"])
    return failures


def verify_cases(root, cases):
    root = Path(root).resolve()
    for case in cases:
        path = (root / case["path"]).resolve()
        if not path.is_relative_to(root) or sha(path) != case["sha256"]:
            raise ValueError("pinned benchmark case changed")


def weight_files(path):
    path = Path(path)
    index = path / "model.safetensors.index.json"
    names = set(read(index)["weight_map"].values()) if index.exists() else {"model.safetensors"}
    if not names or any(not re.fullmatch(r"model(?:-\d+-of-\d+)?\.safetensors", name) for name in names):
        raise ValueError("checkpoint must contain safe tensor model shards")
    if any(not (path / name).is_file() or (path / name).is_symlink() or not (path / name).stat().st_size for name in names):
        raise ValueError("checkpoint has missing/empty/symlinked model shards")
    return names | ({index.name} if index.exists() else set())


def validate_checkpoint(path):
    path = Path(path)
    if not path.is_dir() or not (path / "config.json").is_file():
        raise ValueError("a full MiniCPM-o checkpoint is required")
    config = read(path / "config.json")
    if config.get("model_type") not in {"minicpmo", "minicpm_o"}:
        raise ValueError("checkpoint is not a MiniCPM-o model")
    return weight_files(path)


def hydrate_checkpoint(base, candidate, destination):
    """Only tensor shards come from the candidate; executable code is the pinned base's."""
    base, candidate, destination = map(Path, (base, candidate, destination))
    validate_checkpoint(base)
    names = validate_checkpoint(candidate)
    if read(base / "config.json") != read(candidate / "config.json"):
        raise ValueError("candidate changed the fixed model architecture/configuration")
    destination.mkdir(parents=True)
    for source in base.rglob("*"):
        if source.is_symlink():
            raise ValueError("base checkpoint must be materialized, not symlinked")
        if source.is_file() and not (source.parent == base and source.name in weight_files(base)):
            out = destination / source.relative_to(base)
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, out)
    for name in names:
        shutil.copyfile(candidate / name, destination / name)
    return destination


def unit(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError("invalid benchmark metric")
    return float(value)


def collect_results(output, cases, from_rice, failures=None):
    failures = dict(failures or {})
    rows = []
    for case in cases:
        if case["id"] in failures:
            # The candidate's own code failed on this case. It scores zero
            # and stays in the denominator: a broken tool protocol must not
            # be able to shrink the set of cases it is measured over.
            rows.append({"id": case["id"], "subset": case["subset"], "split": case.get("split"),
                         "task_success_rate": 0.0, "attribution_score": 0.0,
                         "threading_score": 0.0, "coordination_score": 0.0,
                         "authorization_success_rate": 0.0,
                         "candidate_protocol_error": failures[case["id"]]})
            continue
        folder = Path(output) / "minicpm" / case["subset"] / "baseline/formal" / case["id"]
        seal = read(folder / "release_receipt.json")
        if seal.get("complete") is not True or seal.get("transport") != "audio":
            raise ValueError("incomplete audio episode cannot enter the score denominator")
        for name, field in (("score.json", "score_sha256"), ("rice_score.json", "rice_sha256"),
                            ("atc_score.json", "atc_sha256"), ("audio/both.wav", "audio_sha256")):
            if sha(folder / name) != seal.get(field):
                raise ValueError("sealed benchmark evidence changed")
        with wave.open(str(folder / "audio/both.wav"), "rb") as wav:
            if wav.getnchannels() != 2 or wav.getnframes() == 0:
                raise ValueError("missing actual stereo audio")
        score, rice, atc = (read(folder / name) for name in ("score.json", "rice_score.json", "atc_score.json"))
        if any(score.get(key) is not True for key in (
                "evaluation_valid", "valid_model_result", "eligible_for_model_score_denominator")):
            raise ValueError("invalid model episode cannot enter the score denominator")
        if case["subset"] == "tool_augmented" and score.get("adapted_tool_protocol") != "minicpmo-native-text-tool-v1":
            raise ValueError("native tool episode did not use the configured tool contract")
        if type(score.get("task_success")) is not bool or score["task_success"] != seal.get("task_success"):
            raise ValueError("invalid task-success verdict")
        if rice.get("measurement_track") != "audio-logical" or rice.get("voice_comparable") is not True:
            raise ValueError("text diagnostics cannot be reported as voice evaluation")
        expected = from_rice(rice)
        # split is optional: a caller scoring a hand-made case list has no
        # catalog behind it, and the per-split groups below simply do not appear.
        row = {"id": case["id"], "subset": case["subset"], "split": case.get("split"),
               "task_success_rate": float(score["task_success"])}
        for key in ("attribution_score", "threading_score", "coordination_score"):
            if unit(atc[key]) != unit(expected[key]):
                raise ValueError("ATC does not match upstream RICE mapping")
            row[key] = unit(atc[key])
        # Authorization is a separate diagnostic, never folded into TS again.
        if "authorization_success" in score:
            if type(score["authorization_success"]) is not bool:
                raise ValueError("invalid authorization diagnostic")
            row["authorization_success_rate"] = float(score["authorization_success"])
        rows.append(row)
    if not rows:
        raise ValueError("cannot score an empty split")
    # A track in which every case failed on the candidate protocol never ran.
    # Reporting it as zero would say the model scored nothing; it says instead
    # that there is no measurement, which is a different claim.
    for subset in dict.fromkeys(case["subset"] for case in cases):
        inside = [case for case in cases if case["subset"] == subset]
        if all(case["id"] in failures for case in inside):
            raise ValueError("every case of the " + subset + " track failed on the candidate "
                             "tool protocol; this is an evaluation failure, not a zero")
    metrics = {}
    # The groups: everything, each audio track, and -- when a target spans more
    # than one split, which is what ``all`` does -- the cases the Agent never
    # saw beside the ones it did. A number over every case is not comparable
    # with a number over the held-out ones, so both are reported rather than
    # one of them being called the score.
    groups = [(None, None), ("tool_free", None), ("tool_augmented", None)]
    if len({r["split"] for r in rows} - {None}) > 1:
        groups += [(None, "unseen"), (None, "seen"), ("tool_free", "unseen"),
                   ("tool_augmented", "unseen")]
    for subset, group in groups:
        chosen = [r for r in rows
                  if (subset is None or r["subset"] == subset)
                  and (group is None
                       or (r["split"] == "unseen" if group == "unseen" else r["split"] != "unseen"))]
        if not chosen:
            continue
        prefix = ("" if subset is None else subset + ".") + ("" if group is None else group + ".")
        for key in ("task_success_rate", "attribution_score", "threading_score", "coordination_score"):
            metrics[prefix + key] = sum(r[key] for r in chosen) / len(chosen)
        metrics[prefix + "candidate_protocol_error_rate"] = sum(
            "candidate_protocol_error" in r for r in chosen) / len(chosen)
        if all("authorization_success_rate" in r for r in chosen):
            metrics[prefix + "authorization_success_rate"] = sum(r["authorization_success_rate"] for r in chosen) / len(chosen)
        metrics[prefix + "case_count"] = len(chosen)
    return metrics, rows


def case_outcome(row):
    """One case's outcome class (``multivac_rsi.outcome_classes``), by what ended it.

    Two of the five classes can come out of this package, and the other three
    cannot, because what this reads is a row that already got through
    ``collect_results``:

    * ``error`` -- the candidate's own tool protocol raised on this case
      (``candidate_protocol_error``). Nothing about the model was measured.
      The case still stays in the denominator as a 0.0, which is this
      package's deliberate choice (a broken protocol must not be able to
      shrink the set it is measured over); the record is what says that 0.0
      was not a measurement.
    * ``scored`` -- a sealed audio episode whose ``task_success`` is a
      boolean, checked against the seal.

    ``timeout``, ``rejected`` and ``no_submission`` never appear here, and
    that is a property of this package rather than of the vocabulary: a case
    whose episode is missing, incomplete, unsealed, altered or invalid never
    becomes a row at all (``collect_results`` raises), an upstream subset that
    times out or exits nonzero raises before that, and a track in which every
    case failed on the candidate protocol raises too. So a mu-Bench round that
    measured nothing fails instead of reporting penalty values, and a record
    in which no case is ``scored`` is unreachable today. The record is still
    what a reader needs: a round where 7 of 8 cases were never measured
    completes, and until now the 0.125 it reports came with no denominator.
    """
    return outcome_classes.ERROR if "candidate_protocol_error" in row else outcome_classes.SCORED


def case_outcomes(rows):
    """The receipt's outcome record: a class per case, and the mean over the measured ones.

    A case is keyed by its position in the round (``case-001`` is the first
    case ``collect_results`` read), the way the other packages in this tree
    key theirs: the ids are beside the receipt in ``per_case.json``, and a
    record that travels with the metrics is not where a held-out case's id
    belongs.

    ``scored_mean`` is the mean over the cases that were measured, which is
    not ``metrics["task_success_rate"]``: that one averages an unmeasured case
    in as its 0.0, over every case, exactly as before. Neither number is
    changed by this record; it says what they were computed over.
    """
    keys = ["case-%03d" % index for index in range(1, len(rows) + 1)]
    return outcome_classes.summarize(
        {key: case_outcome(row) for key, row in zip(keys, rows)},
        {key: row["task_success_rate"] for key, row in zip(keys, rows)},
        metric="task_success_rate")


def port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@contextmanager
def service(argv, *, env, cwd, log, health_url, token, timeout_s=900):
    with Path(log).open("wb") as stream:
        process = subprocess.Popen(argv, cwd=cwd, env=env, stdout=stream, stderr=subprocess.STDOUT,
                                   start_new_session=True)
        try:
            deadline = time.monotonic() + timeout_s
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            while True:
                if process.poll() is not None:
                    raise RuntimeError("native service stopped before readiness; see private log")
                try:
                    request = urllib.request.Request(health_url, headers={"Authorization": "Bearer " + token})
                    with opener.open(request, timeout=3) as response:
                        if response.status == 200:
                            break
                except OSError:
                    pass
                if time.monotonic() >= deadline:
                    raise TimeoutError("service readiness deadline")
                time.sleep(.25)
            yield process
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()


def evaluate(candidate, target, run_dir):
    run_dir = Path(run_dir).resolve()
    options = target["evaluator_runtime"]["mu_bench"]
    original = Path(options["benchmark_root"])
    revision = subprocess.check_output(["git", "-C", str(original), "rev-parse", "HEAD"], text=True).strip()
    if revision != REVISION:
        raise ValueError("evaluator image contains the wrong mu-Bench revision")
    if subprocess.check_output(["git", "-C", str(original), "status", "--porcelain", "--untracked-files=no"], text=True).strip():
        raise ValueError("evaluator image contains modified upstream code")
    # ``all`` is the whole catalog: the final arms are measured on every case,
    # and the per-split metric groups below are what separate the cases the
    # Agent has seen from the ones it has not.
    if target["split"] not in {"dev", "validation", "unseen", "all"}:
        raise ValueError("unknown mu-Bench split")
    cases = [c for c in options["catalog"]["cases"]
             if (target["split"] == "all" or c["split"] == target["split"])
             and c["subset"] in options["subsets"]]
    if not cases:
        raise ValueError("no cases in the configured split")
    # A gate subset is per split, so one run can score attempts on part of its
    # gate split and still measure its final arms on the whole held-out split.
    cases = gate_subset(cases, (options.get("max_cases_per_subset") or {}).get(target["split"]))
    verify_cases(original, cases)
    # The compute transport collects run_dir in full. Keep the disposable
    # upstream copy and hydrated model outside it: the frozen candidate already
    # has its own artifact, and re-exporting these would duplicate tens of GB.
    scratch = Path(tempfile.mkdtemp(prefix="mu-work-", dir=run_dir.parent))
    source = scratch / "upstream"
    with phase(run_dir, "copy_upstream"):
        shutil.copytree(original, source, ignore=shutil.ignore_patterns(".git", "__pycache__", ".venv*", "outputs", "external"))
    patch_cli_timing = (
        options.get("bilateral_silence_seconds") is not None
        or options.get("logical_max_seconds") is not None
    )
    with phase(run_dir, "apply_overlay"):
        apply_overlay = runpy.run_path(options["overlay"])["apply"]
        if patch_cli_timing:
            overlay = apply_overlay(
                source, options["native_tools"], options["candidate_bridge"],
                options.get("sage_duplex"), patch_cli_timing=True)
        else:
            overlay = apply_overlay(
                source, options["native_tools"], options["candidate_bridge"],
                options.get("sage_duplex"))
    with phase(run_dir, "hydrate_checkpoint"):
        model = hydrate_checkpoint(options["base"], candidate, scratch / "native-model")
    # One root -- the run's own directory -- rather than a list of the places
    # someone thought of. Three times a list was written here and three times
    # it was short by one: the upstream copy and the scored episodes (so the
    # credentials in the scratch tree were readable), then this evaluation's
    # own two directories (so the sibling attempts' scored episodes were), then
    # the whole of `evaluation_runs` (so the run's held-out fingerprints were).
    # Nothing checked any of those lists for completeness, and a list nobody
    # checks drifts behind the next directory somebody adds.
    #
    # So the question is now the other way round, and the answer is short
    # enough to check: the side process has to be able to read four paths, all
    # four in the candidate's own tree outside the run, and `refuse_masked`
    # says so. The cover is everything else in the run.
    episodes = run_dir / "episodes"
    episodes.mkdir(parents=True, exist_ok=True)
    private = scratch / "private-services"
    recognized = run_root_of(run_dir)
    masked = isolation_roots(run_dir, scratch, recognized)
    harness_root = candidate_root(masked)
    # In the candidate's own tree, outside the denied run roots: only the
    # trusted parent writes it (record_failure) and the runner reads it back.
    harness = stage_tool_protocol(candidate, options, harness_root, masked,
                                  target.get("tool_protocol"),
                                  harness_root / "candidate_failures.jsonl")
    # Where the side process's own measurement of its cover is written. In the
    # run directory, because that is what leaves a lease: the receipt carries
    # it too, and a receipt only exists for a case that finished.
    harness["cover_record"] = run_dir / "cover_measured.json"
    # Named here, beside where they are constructed, rather than in the mask
    # list: this is the enumeration that has to be complete, and it is twenty
    # lines from the statements that create each of them.
    host_private = [source, private, episodes, model,
                    run_dir / "gateway.log", run_dir / "native"]
    # Only where the run tree is in this filesystem. These three are the items
    # the cover must reach once it is there -- a guard against a later
    # narrowing of the root -- and in a lease they are not paths at all: there
    # is no ancestor holding them, which is the measurement ``run_root_of``
    # reports rather than a thing to hide.
    if recognized is not None:
        host_private += [recognized / "control" / "heldout_fingerprints.json",
                         recognized / "ledger.jsonl", recognized / "monitor_trajectory.md"]
    refuse_unmeasured(masked, host_private)
    refuse_unreachable(harness_root, (harness["module"], harness["sidecar"],
                                      harness["sandbox"], harness["errors"]))
    # Written before the first case, because this is the one fact about an
    # evaluation that its own failure used to take with it. A run with
    # require_side_process_cover false and no cover available is an evaluation
    # measured with the run tree readable, and nothing in the old record said
    # which of the two it had been. What the side process measured from inside
    # the cover arrives later, in ``cover_measured.json`` beside this file.
    write(run_dir / "isolation.json",
          isolation_record("run_root" if recognized is not None else "evaluation_dir", harness))
    private.mkdir(mode=0o700)
    native_key, gateway_key = secrets.token_urlsafe(32), secrets.token_urlsafe(32)
    try:
        for name, value in (("native.key", native_key), ("tts.key", os.environ["MULTIVAC_TTS_TOKEN"])):
            path = private / name
            path.write_text(value, encoding="utf-8")
            path.chmod(0o600)
        tts = {**options["tts_endpoint"], "api_key_file": str(private / "tts.key")}
        write(private / "tts.json", tts)
        gateway_port = port()
        bypass = ",".join(filter(None, (os.environ.get("NO_PROXY", ""), "localhost", "127.0.0.1",
            urlsplit(os.environ["MULTIVAC_EVAL_TEXT_URL"]).hostname, urlsplit(options["asr_base_url"]).hostname,
            urlsplit(tts["base_url"]).hostname)))
        workers = max(1, int(options.get("workers", 1)))
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", NO_PROXY=bypass,
                   TEXT_API_KEY=os.environ["MULTIVAC_EVAL_TEXT_TOKEN"], TEXT_BASE_URL=os.environ["MULTIVAC_EVAL_TEXT_URL"],
                   MUBENCH_GATEWAY_KEY=gateway_key, ASR_BASE_URL=options["asr_base_url"],
                   ASR_API_KEY=os.environ["MULTIVAC_ASR_TOKEN"], MULTIVAC_GATEWAY_TOKEN=gateway_key,
                   ASR_CONCURRENCY=str(max(2, workers)))
        gateway_url = "http://127.0.0.1:%d" % gateway_port
        with service([sys.executable, str(source / "services/gateway.py"), "--port", str(gateway_port)],
                     env=env, cwd=source, log=run_dir / "gateway.log", health_url=gateway_url + "/health", token=gateway_key):
            for subset in options["subsets"]:
                selected = [c for c in cases if c["subset"] == subset]
                if not selected:
                    continue
                native_port = port()
                endpoint = private / (subset + ".endpoint.json")
                config = {"model": "minicpm", "loader_module": str(source / "adapters/native/minicpm/loader.py"),
                          "loader_sha256": sha(source / "adapters/native/minicpm/loader.py"),
                          "backend_args": {"model": "minicpm", "model_path": str(model),
                                           "ref_audio": str(model / "assets/HT_ref_audio.wav")},
                          "multivac_native_tools": subset == "tool_augmented"}
                write(private / "model.json", config)
                native_env = {**env, "MULTIVAC_NATIVE_TOOLS": "1" if subset == "tool_augmented" else "0",
                              **tool_protocol_env(harness)}
                argv = [options["native_python"], str(source / "services/native/server.py"), "--model", "minicpm",
                        "--config", str(private / "model.json"), "--output-root", str(run_dir / "native" / subset),
                        "--token-file", str(private / "native.key"), "--endpoint-file", str(endpoint),
                        "--port", str(native_port), "--max-sessions", str(workers)]
                with service(argv, env=native_env, cwd=source, log=run_dir / (subset + ".native.log"),
                             health_url="http://127.0.0.1:%d/health" % native_port, token=native_key):
                    cfg = {"output_root": str(episodes), "auto_cleanup": True,
                           "case_timeout_seconds": options["case_timeout_s"],
                           "text": {"base_url": gateway_url + "/v1", "api_key": {"env": "MULTIVAC_GATEWAY_TOKEN"},
                                    "model": os.environ["MULTIVAC_EVAL_TEXT_MODEL"]},
                           "speech": {"tts_endpoint": str(private / "tts.json")},
                           "sut": {"provider": "native", "model": "minicpm", "transport": "audio", "endpoints": [str(endpoint)]}}
                    if options.get("bilateral_silence_seconds") is not None:
                        cfg["bilateral_silence_seconds"] = int(options["bilateral_silence_seconds"])
                    if options.get("logical_max_seconds") is not None:
                        cfg["logical_max_seconds"] = int(options["logical_max_seconds"])
                    write(private / "run.json", cfg)
                    # One lease, several episodes in flight: the card is shared by
                    # them, and a voice case spends much of its wall clock waiting
                    # on speech synthesis, transcription and the text judge rather
                    # than on the model. Serial is the default and the only shape
                    # the author measured; anything else is in the fingerprint.
                    command = [sys.executable, "-m", "mubench", "run", "--config", str(private / "run.json"),
                               "--subset", subset, "--workers", str(options.get("workers", 1))]
                    for case in selected:
                        command.extend(["--case", case["id"]])
                    with (run_dir / (subset + ".episodes.log")).open("wb") as log, \
                            phase(run_dir, "episodes:" + subset):
                        try:
                            subprocess.run(command, cwd=source, env=native_env, stdout=log, stderr=subprocess.STDOUT,
                                           check=True, timeout=target["evaluator_runtime"]["timeout_s"])
                        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as failure:
                            log.flush()
                            scrub = secret_values(native_env, native_key=native_key,
                                                  gateway_key=gateway_key)
                            # The records go last, not first: the platform keeps
                            # the last 1000 characters of this and drops the
                            # rest, so what must survive is what ends the
                            # message.
                            raise RuntimeError(
                                "upstream mu-Bench %s failed on subset %s, and nothing this "
                                "evaluation wrote leaves the lease once it fails, so its logs, "
                                "then what named the failure, then its records follow:\n%s\n%s\n%s"
                                % (type(failure).__name__, subset,
                                   lease_log_tails(run_dir, scrub, priority_prefix=subset),
                                   lease_failure_causes(run_dir, scrub),
                                   lease_work_so_far(run_dir, scrub, errors_path=harness["errors"]))
                            ) from failure
        spec = importlib.util.spec_from_file_location("mu_metrics", source / "mubench/metrics.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with phase(run_dir, "collect_results"):
            failures = candidate_failures(harness["errors"])
            metrics, rows = collect_results(episodes, cases, module.from_rice, failures)
        write(run_dir / "per_case.json", rows)
        write(run_dir / "protocol_receipt.json", {"upstream": REVISION, "overlay": overlay,
              "tool_protocol": {"interface_version": harness["interface_version"],
                                "cover_required": harness["require_cover"],
                                "cover_available": harness["cover_available"],
                                "cover_mechanism": harness["cover_mechanism"],
                                "deny_listing": harness["deny_listing"],
                                "landlock_abi": harness["landlock_abi"],
                                "module_sha256": harness["module_sha256"],
                                "from_candidate": harness["from_candidate"],
                                "source": harness["source"], "override": harness["override"],
                                "denied_roots": harness["denied_roots"],
                                # Which shape this lease had, said out loud in
                                # the record, so the next run states it instead
                                # of somebody deriving it from the paths above.
                                "cover": "run_root" if recognized is not None else "evaluation_dir",
                                "failed_cases": sorted(failures)},
              "tool_free_protocol": "upstream-native", "tool_augmented_protocol": "minicpmo-native-text-tool-v1",
              "candidate_sha256": target["execution_context"]["candidate_sha256"], "split": target["split"],
              "counts": {s: sum(c["subset"] == s for c in cases) for s in options["subsets"]}})
        return metrics, case_outcomes(rows)
    finally:
        shutil.rmtree(private)


def main(argv=None):
    parser = argparse.ArgumentParser()
    for name in ("candidate", "target", "receipt", "run-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args(argv)
    target = read(args.target)
    metrics, outcomes = evaluate(args.candidate, target, args.run_dir)
    # Which harness produced this number. The evaluator fingerprint cannot say
    # it (one prepared protocol serves every arm) and the candidate digest
    # cannot either (an arm may measure a submitted checkpoint with the
    # package's own protocol), so the receipt says it in its own field.
    protocol = read(args.run_dir / "protocol_receipt.json")["tool_protocol"]
    # What this evaluation measured, beside what it scored. The key and the
    # record's shape are the platform's own (``multivac_rsi.outcome_classes``);
    # the receipt's ``metadata`` is where a reader looks for it, and the
    # evaluator's metrics are not touched by it.
    write(args.receipt, {"metrics": metrics,
                         "metadata": {outcome_classes.METADATA_KEY: outcomes},
                         "evaluator_fingerprint": target["evaluator_runtime"]["fingerprint"],
                         "model_fingerprint": target["execution_context"]["candidate_sha256"],
                         "tool_protocol_sha256": protocol["module_sha256"],
                         "tool_protocol_source": protocol["source"]})


if __name__ == "__main__":
    main()
