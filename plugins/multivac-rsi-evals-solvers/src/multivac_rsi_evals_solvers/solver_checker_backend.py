"""Solver-program evaluation against a task's own checker; semantics are configuration.

The candidate is a solver directory. One fresh lease runs it on the instances
of the requested split (or of one shard of it; shards run concurrently), one
instance at a time: only that instance is in the unit, a trusted launcher kills
every process the solver started once it exits, and its output leaves the unit
before the next instance arrives. A second fresh lease runs the task checker on
the retrieved outputs, so candidate code never shares a unit with the checker.
The Host turns checker JSON and fixed reference values into per-instance
scores. Only the configured aggregate metrics leave it, unless the target
declares ``feedback: per_task`` -- then each instance's own measured objective
and the record it is measured against leave it too, and the per-instance
*scores* still do not.

Files an instance holds for its checker only -- a reference answer, a sealed
key -- are declared in the protocol's ``checker_only`` (instance-relative
globs). The checker lease receives the whole instance; the solver lease, and so
the candidate, receives a copy without them (:func:`solver_view`).

A protocol may declare ``feedback_detail: validity``: for a task where any
measured distance on a feedback split is also a distance to the held-out answer
(every split the same unknown), the Agent's feedback then says only whether
each answer was valid -- per-task rows carry ``feasible``, the checker's
reason and the time, and the aggregate feedback only ``feasible_rate``. The
Host still measures and records everything; the final comparison is unchanged.
"""
from __future__ import annotations

from array import array
import base64
from collections import OrderedDict
from collections.abc import Mapping
import ctypes
import fnmatch
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import gc
import hashlib
import json
import math
import os
try:
    import orjson as _orjson
except ImportError:
    _orjson = None
from pathlib import Path
import re
import shutil
import sys
import threading
import time

from multivac_rsi.adapters import EvaluationReceipt
from multivac_rsi.compute.backend import BackendError
from multivac_rsi.compute.lease import LeaseRejected, LeaseSpec, Role
from multivac_rsi.config_snapshot import thaw_json
from multivac_rsi.evaluation_backend import EvaluationCapabilities, EvaluationExecutionError, ThreadedEvaluationBackend
from multivac_rsi.monitor import payload_digest
from multivac_rsi import outcome_classes

NAME = "solver_checker"
SCORES = ("relative_gap", "primal_gap", "ratio", "objective", "lexicographic_pool")
#: The score whose value is a property of the pool rather than of the
#: candidate: the share of the other solutions this one is strictly better
#: than, by the official lexicographic order over the whole load vector.
LEXICOGRAPHIC_POOL = "lexicographic_pool"
FEASIBLE_RATE = "feasible_rate"
#: How a split's instance scores become the one number a target reports.
#:
#: ``mean`` is what this plugin did and still does by default -- a split's
#: score is the average over its instances, and an instance that no attempt
#: improves is averaged away with the rest. ``max`` reports the worst instance
#: instead, which is a different statement about what the task is: that the
#: result is only as good as its hardest case. It is the ROADEF/EURO 2026
#: T-ASR objective read as a worst case ("the worst link's utilisation"),
#: which is why it exists.
#:
#: ``sum`` adds them, which is what a score already expressed as points per
#: instance needs: ``lexicographic_pool`` gives one instance at most one point,
#: so a twelve-instance split sums into [0, 12] -- the range the official
#: cross-team score has.
#:
#: ``mean`` and ``max`` were written when every score mode here was "lower is
#: better", and ``max`` was documented as the worst instance on that basis.
#: That no longer holds for every mode: ``lexicographic_pool`` is
#: higher-is-better, and none of these aggregates reads ``metric.objective``.
#: So under a maximised score ``max`` is the *best* instance while still
#: reading as the worst one. Nothing configured combines them and this does not
#: refuse it; a reader choosing an aggregate has to check which way its score
#: points.
AGGREGATES = ("mean", "max", "sum")
# A split of one instance also reports what was measured and what it is
# measured against, in the problem's own unit. A gap alone reads as a ceiling
# once it reaches zero, which is where several open-problem runs stopped.
# An ``objective`` score *is* the measurement and names no record, so it adds
# neither: there is nothing left to disclose and no record claim to make.
MEASURED = "measured_value"
#: ``feedback_detail`` values: the default discloses each instance's measured
#: value; ``validity`` discloses only whether each answer was valid.
FEEDBACK_DETAILS = ("measure", "validity")
RECORD = "record_value"
# Per-task feedback is that same disclosure at every instance of a multi-instance
# split: one row per instance carrying the instance's own measured objective and
# the record it is measured against, and no ratio, gap or score. A split's mean
# gap tells an algorithm it lost; it does not tell it where, which is why the
# GEPA family cannot be connected to an aggregate-only target at all.
PER_TASK = "per_task"
FEEDBACK_MODES = ("aggregate", "none", PER_TASK)
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")
_PLACEHOLDERS = ("{solver}", "{instance}", "{output}", "{time_limit_s}", "{threads}", "{checker}")
# Staging, launching, retrieving and clearing one instance, on top of its own time.
_INSTANCE_OVERHEAD_S = 60

# Runs one solver instance: argv is <stdout file> <stderr file> <hard limit s> <solver argv...>.
# It is sent inline with every instance, so a solver cannot replace it for later ones. It is a
# child subreaper, so whatever the solver starts, even after setsid or a double fork, stays below
# it, and it is not dumpable, so a solver cannot write into its report. Once the solver exits or
# reaches the hard limit, every process below it is stopped and killed; then it prints one JSON
# report on its own stdout.
_LAUNCHER = r'''
import ctypes, json, os, signal, subprocess, sys, time
out_path, err_path, hard, argv = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4:]
try:
    libc = ctypes.CDLL(None, use_errno=True)
    reaper = libc.prctl(36, 1, 0, 0, 0) == 0
    libc.prctl(4, 0, 0, 0, 0)
except (OSError, AttributeError):
    reaper = False
me = os.getpid()


def below():
    parent = {}
    for name in os.listdir("/proc"):
        if not name.isdigit():
            continue
        try:
            with open("/proc/" + name + "/stat") as handle:
                stat = handle.read()
        except OSError:
            continue
        fields = stat[stat.rfind(")") + 2:].split()
        if len(fields) > 1 and fields[0] != "Z":
            parent[int(name)] = int(fields[1])
    found = set()
    for pid in parent:
        seen, current = set(), parent.get(pid)
        while current is not None and current not in seen:
            if current == me:
                found.add(pid)
                break
            seen.add(current)
            current = parent.get(current)
    return found


def reap():
    while True:
        try:
            pid, _ = os.waitpid(-1, os.WNOHANG)
        except ChildProcessError:
            return
        if pid == 0:
            return


def tail(path):
    with open(path, "rb") as handle:
        handle.seek(0, 2)
        handle.seek(max(0, handle.tell() - 65536))
        return handle.read().decode("utf-8", "replace")


start = time.monotonic()
with open(out_path, "wb") as out, open(err_path, "wb") as err:
    try:
        child = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=out, stderr=err, start_new_session=True)
    except OSError as error:
        child, code, hard_timeout = None, 127, False
        err.write(str(error).encode())
    if child is not None:
        try:
            code, hard_timeout = child.wait(timeout=hard), False
        except subprocess.TimeoutExpired:
            code, hard_timeout = None, True
duration = time.monotonic() - start
killed = set()
for _ in range(200):
    pids = below()
    if not pids:
        break
    killed |= pids
    for sig in (signal.SIGSTOP, signal.SIGKILL):
        for pid in pids:
            try:
                os.kill(pid, sig)
            except OSError:
                pass
    time.sleep(0.02)
    reap()
reap()
print(json.dumps({"launcher": "solver-checker", "exit_code": code, "hard_timeout": hard_timeout,
                  "duration_s": round(duration, 3), "killed": len(killed), "left": len(below()),
                  "subreaper": reaper, "stdout": tail(out_path), "stderr": tail(err_path)}))
'''
_LAUNCH = ["python3", "-I", "-c",
           "import base64;exec(base64.b64decode('" + base64.b64encode(_LAUNCHER.encode()).decode() + "'))"]


class SolverCheckerError(ValueError):
    """The configured protocol or a returned result breaks the solver-checker contract."""


def evaluator_fingerprint(protocol):
    files = (Path(__file__), Path(__file__).with_name("solver_checker.py"))
    manifest = {"protocol": thaw_json(protocol),
                "sources": {p.name + ":" + p.parent.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}}
    return "solver-checker@sha256:" + hashlib.sha256(json.dumps(manifest, sort_keys=True,
        separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def validate_solver_program(path, *, kind, entrypoint, max_bytes):
    """Digest of a solver directory with its entrypoint; links and oversize trees are rejected."""
    root = Path(path)
    if root.is_symlink() or not root.is_dir():
        raise SolverCheckerError("solver candidate must be a directory")
    size = 0
    for item in root.rglob("*"):
        if item.is_symlink():
            raise SolverCheckerError("solver candidate must not contain links")
        if item.is_file():
            size += item.stat().st_size
    if size > max_bytes:
        raise SolverCheckerError("solver candidate exceeds the configured size")
    if not (root / entrypoint).is_file():
        raise SolverCheckerError("solver candidate lacks its entrypoint " + entrypoint)
    return payload_digest(kind=kind, answers={}, path=root)


def _vector_quantiles(mine) -> dict[str, float]:
    """Self-vector summary statistics from descending load vector ``mine``."""
    if not mine:
        return {}
    is_rle = isinstance(mine, _RleVector)
    length = mine.total_len if is_rle else len(mine)
    if is_rle:
        top10_mean = mine.top_mean(10)
        top100_mean = mine.top_mean(100)
        at = mine.value_at
    else:
        top10_mean = float(sum(mine[:10]) / min(10, length))
        top100_mean = float(sum(mine[:100]) / min(100, length))
        at = mine.__getitem__
    pos = 0.95 * (length - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    v_lo = at(length - 1 - lo)
    v_hi = at(length - 1 - hi)
    p95 = float(v_lo + (pos - lo) * (v_hi - v_lo))
    return {"top10_mean": top10_mean, "top100_mean": top100_mean, "p95": p95}


def _bucket_from_idx(idx: int) -> str:
    return "head" if idx < 10 else ("mid" if idx < 100 else "tail")


def _compare_vectors_bucket(mine, ref_vec) -> tuple[str, str]:
    """Return ``(vs_designated, first_diff_bucket)`` using fixed rank cutoffs."""
    if mine is None and ref_vec is None:
        return "tied", "equal"
    if mine is None:
        return "worse", "head"
    if ref_vec is None:
        return "better", "head"
    if isinstance(mine, _RleVector) and isinstance(ref_vec, _RleVector):
        cmp, idx = _diff_rle_vectors(mine, ref_vec)
    elif isinstance(mine, _RleVector):
        cmp, idx = _diff_rle_and_dense(mine, ref_vec)
    elif isinstance(ref_vec, _RleVector):
        cmp, idx = _diff_rle_and_dense(ref_vec, mine)
        cmp = -cmp
    else:
        limit = min(len(mine), len(ref_vec))
        for idx in range(limit):
            if mine[idx] != ref_vec[idx]:
                return ("better" if mine[idx] < ref_vec[idx] else "worse"), _bucket_from_idx(idx)
        if len(mine) == len(ref_vec):
            return "tied", "equal"
        return ("better" if len(mine) < len(ref_vec) else "worse"), _bucket_from_idx(limit)
    if cmp == 0:
        return "tied", "equal"
    return ("better" if cmp < 0 else "worse"), _bucket_from_idx(idx)


def _instance_objective_direction(protocol) -> str:
    """Direction of per-instance ``objective`` values under a pool metric."""
    for item in protocol.get("also") or ():
        if isinstance(item, Mapping) and item.get("score") == "objective":
            direction = item.get("objective")
            if direction in ("minimize", "maximize"):
                return str(direction)
    return "minimize"


def instance_rows(protocol, results, runs, ids, *, pool_context=None):
    """One row per instance: its own figure, never its score.

    ``record_value`` is omitted exactly where :func:`extra_metrics` omits it --
    an ``objective`` score *is* the measurement and claims no record, so there
    is no record to disclose. An instance the checker rejected reports no
    measured value and says, in the checker's own word, why not.
    """
    metric = protocol["metric"]
    claims_record = metric["score"] != "objective"
    validity_only = protocol.get("feedback_detail") == "validity"
    is_pool = metric["score"] == LEXICOGRAPHIC_POOL and not validity_only
    references = protocol["references"]
    comp_vectors = (pool_context or {}).get("comparison_vectors") if is_pool else None
    best_seen_map = (pool_context or {}).get("best_seen_by_instance") if is_pool else None
    obj_direction = _instance_objective_direction(protocol) if is_pool else "minimize"
    rows = {}
    for name in ids:
        result, run = results[name], runs.get(name) or {}
        feasible = result.get("feasible") is True
        objective = result.get("objective")
        row = {"feasible": feasible}
        if validity_only:
            pass
        elif (feasible and not isinstance(objective, bool)
                and isinstance(objective, (int, float)) and math.isfinite(objective)):
            row[MEASURED] = float(objective)
        else:
            row["feasible"] = False
        if claims_record and name in references and not validity_only:
            ref_obj = reference_objective(references[name])
            row[RECORD] = ref_obj
            if is_pool:
                row["reference_value"] = ref_obj
        if is_pool:
            mine = _RleVector(_arrays=_rle_at_arrays(result, metric)) if _is_measured(result, _POOL_MODE) else None
            if mine is not None:
                row.update(_vector_quantiles(mine))
            if isinstance(best_seen_map, Mapping) and name in best_seen_map and best_seen_map[name] is not None:
                row["best_seen_value"] = float(best_seen_map[name])
            else:
                finite_objs = [v for v in (row.get("reference_value"), row.get(MEASURED)) if v is not None]
                if finite_objs:
                    row["best_seen_value"] = float(
                        min(finite_objs) if obj_direction == "minimize" else max(finite_objs)
                    )
            if isinstance(comp_vectors, Mapping) and comp_vectors:
                if name in comp_vectors:
                    vs_des, bucket = _compare_vectors_bucket(mine, comp_vectors[name])
                    row["vs_designated"] = vs_des
                    row["first_diff_bucket"] = bucket
            elif name in references:
                ref_vec = _reference_rle_vec(references[name], metric)
                if ref_vec is not None:
                    vs_des, bucket = _compare_vectors_bucket(mine, ref_vec)
                    row["vs_designated"] = vs_des
                    row["first_diff_bucket"] = bucket
        duration = run.get("duration_s")
        if isinstance(duration, (int, float)) and not isinstance(duration, bool):
            row["seconds"] = round(float(duration), 2)
        reason = result.get("reason")
        if isinstance(reason, str) and reason:
            row["note"] = reason[:128]
        rows[name] = row
    return rows


def extra_metrics(protocol, split):
    """What a split reports beside the scored pair.

    A gap over one instance also reports that measurement and the record it was
    measured against, because a gap of zero reads as a ceiling. An ``objective``
    score is already the measurement and claims no record.
    """
    if protocol["metric"]["score"] == "objective":
        return ()
    return (MEASURED, RECORD) if len(protocol["splits"].get(split) or ()) == 1 else ()


def aggregate_of(metric) -> str:
    """How ``metric`` turns per-instance scores into one number.

    Absent means ``mean``, because that is what every protocol frozen before
    this key existed did, and a protocol that does not declare the key does not
    carry it -- so those protocols' evaluator fingerprints are unchanged.
    """
    how = metric.get("aggregate", "mean")
    if how not in AGGREGATES:
        raise SolverCheckerError("metric.aggregate is one of " + ", ".join(AGGREGATES))
    return how


def aggregate_scores(scores, metric) -> float:
    """One number for a split, by ``metric.aggregate``."""
    values = list(scores)
    if not values:
        raise SolverCheckerError("a split with no instances has no score")
    how = aggregate_of(metric)
    if how == "max":
        if metric.get("objective") == "maximize":
            # Documented in AGGREGATES, and a comment is not a guard: the
            # number would be the best instance under a field name that reads
            # as the worst one.
            raise SolverCheckerError(
                "metric.aggregate max reports the worst instance only for a score where lower is"
                " better; under objective maximize it reports the best instance while reading as"
                " the worst, so it is refused rather than reported under that name")
        return max(values)
    if how == "sum":
        return float(sum(values))
    return sum(values) / len(values)


def reported_metrics(protocol) -> tuple[dict, ...]:
    """The metrics a target reports beside ``feasible_rate``: the scored one, then the rest.

    Each entry of ``also`` is the scored metric with its own fields over it, so
    a second metric says only what differs from the first -- usually its own
    ``score`` mode -- and inherits the objective, the penalty and the scale
    floor rather than restating them. Reported, never optimised: the gate, the
    stop threshold and the selection all read the first.

    The one field that is **not** inherited is the aggregate: an entry that
    does not state one is a mean, as every metric here was before the key
    existed. Inheriting it instead would make a reported metric's aggregate
    depend on the scored metric's, so ``{"score": "relative_gap"}`` under a
    worst-case score would be the worst instance's gap while reading as the
    mean gap -- and the front end validates these entries against a default of
    ``mean``, so the two halves would also disagree.
    """
    primary = dict(protocol["metric"])
    extra = protocol.get("also") or ()
    return (primary, *({**primary, "aggregate": "mean", **dict(item)} for item in extra))


def reference_objective(reference):
    """The record number out of a reference, which may carry more than a number.

    A pool score ranks load vectors, so the official source's references map an
    instance to ``{"objective": ..., "saturations_rle": ...,
    "saturations_decimal_places": ...}``. Every other frozen source maps it to
    a bare number and must keep reading: adding a key nothing there consults
    would change their checksums, and so the evaluator fingerprint of tasks
    that are already measured.

    This is the one place either shape is unwrapped, so the writer that
    validates a source (``finalize_source``) and the readers that score against
    it cannot disagree about which shapes are acceptable.

    The refusal is this plugin's own error rather than the ``TypeError`` that
    ``float()`` raises on a mapping: a malformed reference is the frozen
    source's defect, and a TypeError surfacing out of a scoring call reads as
    the candidate's.
    """
    value = reference.get("objective") if isinstance(reference, Mapping) else reference
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise SolverCheckerError(
            "a reference must be a finite number, or a mapping whose 'objective' is one; got "
            + repr(value)[:64])
    return float(value)


def expand_rle(pairs) -> tuple[float, ...]:
    """The vector a run-length encoded one stands for.

    Refused rather than shortened when it cannot be read. Lexicographic order
    stops at the first difference, so a vector silently read short compares as
    better than it is, and the comparison would favour exactly the solutions
    whose encoding was damaged.
    """
    if isinstance(pairs, (str, bytes)) or not isinstance(pairs, (list, tuple)):
        raise SolverCheckerError("a run-length vector is a list of [value, count] pairs")
    out: list[float] = []
    for item in pairs:
        if isinstance(item, (str, bytes)) or not isinstance(item, (list, tuple)) or len(item) != 2:
            raise SolverCheckerError("a run-length vector is a list of [value, count] pairs")
        value, count = item
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise SolverCheckerError("a run-length vector's values are finite numbers")
        if isinstance(count, bool) or not isinstance(count, int) or count < 1:
            raise SolverCheckerError("a run-length vector's counts are positive integers")
        out.extend([float(value)] * count)
    if not out:
        raise SolverCheckerError("a run-length vector encodes at least one value")
    return tuple(out)


#: Enough of a metric for :func:`_is_measured` to apply the pool mode's rule,
#: for reading pool members whose own metric is not at hand. It carries no
#: precision, so it is never enough for :func:`_vector_at`: that one is always
#: given the run's real metric.
_POOL_MODE = {"score": LEXICOGRAPHIC_POOL}


def _is_measured(result, metric=None) -> bool:
    """Whether this instance carries a measurement rather than earning the penalty.

    :func:`instance_score` and :func:`instance_outcome` have to agree about
    which instances are scored -- the constraint :func:`instance_outcome`
    states in its own docstring -- so both read this and neither repeats it.

    Under ``lexicographic_pool`` the measurement is the vector and not the
    objective: a result carrying a finite objective but no vector has nothing
    to rank against the pool. ``metric`` is optional because
    ``plan_harness_backend`` asks for an outcome with the result alone, and
    without it this is the predicate every other mode has always used.
    """
    objective = result.get("objective")
    if (result.get("feasible") is not True or isinstance(objective, bool)
            or not isinstance(objective, (int, float)) or not math.isfinite(objective)):
        return False
    if metric is not None and metric.get("score") == LEXICOGRAPHIC_POOL:
        rle = result.get("saturations_rle")
        return isinstance(rle, (list, tuple)) and not isinstance(rle, (str, bytes)) and bool(rle)
    return True


_U32_MAX = 0xFFFFFFFF


def _canonical_rle_arrays(pairs) -> tuple[array, array, int]:
    """Validate and canonicalize a run-length vector into packed C arrays ``(vals, counts, total_len)``.

    Normalizes ``-0.0`` to ``+0.0`` and chooses ``array('I')`` iff every merged
    run count fits in unsigned 32-bit, otherwise upgrading to ``array('Q')`` so
    canonical vectors with identical runs always share identical typecodes and bytes.
    """
    if isinstance(pairs, (str, bytes)) or not isinstance(pairs, (list, tuple)):
        raise SolverCheckerError("a run-length vector is a list of [value, count] pairs")
    vals = array("d")
    counts = array("I")
    prev_v: float | None = None
    prev_c = 0
    total_len = 0
    isfinite = math.isfinite
    for item in pairs:
        if isinstance(item, (str, bytes)) or not isinstance(item, (list, tuple)) or len(item) != 2:
            raise SolverCheckerError("a run-length vector is a list of [value, count] pairs")
        value, count = item
        tv = type(value)
        if tv is float:
            if not isfinite(value):
                raise SolverCheckerError("a run-length vector's values are finite numbers")
            fv = value
        elif tv is int:
            fv = float(value)
        elif isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value):
            raise SolverCheckerError("a run-length vector's values are finite numbers")
        else:
            fv = float(value)
        if fv == 0.0:
            fv = 0.0
        tc = type(count)
        if tc is int:
            if count < 1:
                raise SolverCheckerError("a run-length vector's counts are positive integers")
        elif isinstance(count, bool) or not isinstance(count, int) or count < 1:
            raise SolverCheckerError("a run-length vector's counts are positive integers")
        total_len += count
        if prev_v is None:
            prev_v = fv
            prev_c = count
        elif fv == prev_v:
            prev_c += count
        else:
            if prev_c > _U32_MAX and counts.typecode == "I":
                counts = array("Q", counts)
            vals.append(prev_v)
            counts.append(prev_c)
            prev_v = fv
            prev_c = count
    if prev_v is None:
        raise SolverCheckerError("a run-length vector encodes at least one value")
    if prev_c > _U32_MAX and counts.typecode == "I":
        counts = array("Q", counts)
    vals.append(prev_v)
    counts.append(prev_c)
    return vals, counts, total_len


def _canonical_rle(pairs) -> tuple[tuple[float, int], ...]:
    """Validate and canonicalize a run-length vector, merging adjacent equal runs.

    Enforces the exact same invariants as :func:`expand_rle` while keeping the
    run-length representation compact so lexicographic comparison runs in
    ``O(len(a) + len(b))`` instead of expanding 50k-float dense tuples.
    """
    vals, counts, _ = _canonical_rle_arrays(pairs)
    return tuple(zip(vals, counts))


def _rle_at_arrays(result, metric) -> tuple[array, array, int]:
    """Packed canonical RLE arrays for ``result``, enforcing :func:`_vector_at` checks."""
    want = metric.get("decimal_places")
    if isinstance(want, bool) or not isinstance(want, int) or want < 0:
        raise SolverCheckerError(
            "a " + LEXICOGRAPHIC_POOL + " metric must declare decimal_places: the official order is"
            " read at a stated precision, and the same vectors compared at another one are a"
            " different order")
    got = result.get("saturations_decimal_places")
    if isinstance(got, bool) or not isinstance(got, int) or got != want:
        raise SolverCheckerError(
            "saturations_decimal_places is %r; a " % (got,) + LEXICOGRAPHIC_POOL
            + " metric at %d decimal places cannot compare it, because the checker"
            " has to be asked for that precision" % (want,))
    vals, counts, total_len = _canonical_rle_arrays(result["saturations_rle"])
    declared = result.get("saturations_length")
    if declared is not None:
        if isinstance(declared, bool) or not isinstance(declared, int) or declared < 0:
            raise SolverCheckerError("saturations_length must be a non-negative integer")
        if total_len != declared:
            raise SolverCheckerError(
                "the load vector expands to " + str(total_len) + " entries but declares "
                + str(declared))
    return vals, counts, total_len


def _rle_at(result, metric) -> tuple[tuple[float, int], ...]:
    """Canonical RLE load vector for ``result``, enforcing the exact same checks as :func:`_vector_at`."""
    vals, counts, _ = _rle_at_arrays(result, metric)
    return tuple(zip(vals, counts))


def _compare_rle_arrays(a_vals, a_counts, b_vals, b_counts) -> int:
    """Lexicographically compare two canonical packed RLE vectors in ``O(len(a_vals) + len(b_vals))``."""
    ia = ib = 0
    na, nb = len(a_vals), len(b_vals)
    if na == 0 or nb == 0:
        return -1 if na < nb else (1 if na > nb else 0)
    rem_a = a_counts[0]
    rem_b = b_counts[0]
    while True:
        va = a_vals[ia]
        vb = b_vals[ib]
        if va != vb:
            return -1 if va < vb else 1
        if rem_a < rem_b:
            rem_b -= rem_a
            ia += 1
            if ia == na:
                return -1
            rem_a = a_counts[ia]
        elif rem_b < rem_a:
            rem_a -= rem_b
            ib += 1
            if ib == nb:
                return 1
            rem_b = b_counts[ib]
        else:
            ia += 1
            ib += 1
            if ia == na:
                return 0 if ib == nb else -1
            if ib == nb:
                return 1
            rem_a = a_counts[ia]
            rem_b = b_counts[ib]


def _diff_rle_vectors(a: "_RleVector", b: "_RleVector") -> tuple[int, int]:
    """Return ``(cmp, first_diff_idx)`` for two canonical ``_RleVector`` instances."""
    if a is b or a == b:
        return 0, -1
    ia = ib = idx = 0
    a_vals, a_counts = a.vals, a.counts
    b_vals, b_counts = b.vals, b.counts
    na, nb = len(a_vals), len(b_vals)
    if na == 0 or nb == 0:
        if na == nb:
            return 0, -1
        return (-1 if na < nb else 1), 0
    rem_a = a_counts[0]
    rem_b = b_counts[0]
    while True:
        va = a_vals[ia]
        vb = b_vals[ib]
        if va != vb:
            return (-1 if va < vb else 1), idx
        step = rem_a if rem_a < rem_b else rem_b
        idx += step
        rem_a -= step
        rem_b -= step
        if rem_a == 0:
            ia += 1
            if ia == na:
                if rem_b == 0 and ib + 1 == nb:
                    return 0, -1
                return -1, idx
            rem_a = a_counts[ia]
        if rem_b == 0:
            ib += 1
            if ib == nb:
                return 1, idx
            rem_b = b_counts[ib]


def _diff_rle_and_dense(rle_vec: "_RleVector", dense) -> tuple[int, int]:
    """Return ``(cmp, first_diff_idx)`` comparing a packed ``_RleVector`` against a dense sequence."""
    n_dense = len(dense)
    idx = 0
    vals = rle_vec.vals
    counts = rle_vec.counts
    for i in range(len(counts)):
        va = vals[i]
        ca = counts[i]
        end = idx + ca
        limit = end if end < n_dense else n_dense
        for j in range(idx, limit):
            vb = dense[j]
            if va != vb:
                return (-1 if va < vb else 1), j
        if end > n_dense:
            return 1, n_dense
        idx = end
    if idx == n_dense:
        return 0, -1
    return -1, idx


def _compare_rle(a, b) -> int:
    """Compare two RLE vectors lexicographically in ``O(len(a) + len(b))`` without expansion.

    Accepts both ``_RleVector`` instances and legacy ``(value, count)`` pair
    sequences, matching ``expand_rle(a) < / == / > expand_rle(b)`` bit-for-bit.
    """
    if a is b:
        return 0
    if isinstance(a, _RleVector) and isinstance(b, _RleVector):
        if a == b:
            return 0
        return _compare_rle_arrays(a.vals, a.counts, b.vals, b.counts)
    va, ca = (a.vals, a.counts) if isinstance(a, _RleVector) else (
        (array("d"), array("I")) if len(a) == 0 else _canonical_rle_arrays(a)[:2]
    )
    vb, cb = (b.vals, b.counts) if isinstance(b, _RleVector) else (
        (array("d"), array("I")) if len(b) == 0 else _canonical_rle_arrays(b)[:2]
    )
    return _compare_rle_arrays(va, ca, vb, cb)


class _RleVector:
    """Compact packed-array canonical RLE load vector for sorting, ranking, and quantiles."""

    __slots__ = ("vals", "counts", "total_len", "_hash")

    def __init__(
        self,
        pairs=None,
        *,
        _canonical: bool = False,
        _arrays: tuple[array, array, int] | None = None,
    ):
        if _arrays is not None:
            vals, counts, total_len = _arrays
        elif _canonical:
            if not pairs:
                raise SolverCheckerError("a run-length vector encodes at least one value")
            max_c = max(c for _, c in pairs)
            typecode = "I" if max_c <= _U32_MAX else "Q"
            vals = array("d", (0.0 if v == 0.0 else float(v) for v, _ in pairs))
            counts = array(typecode, (c for _, c in pairs))
            total_len = sum(counts)
        else:
            vals, counts, total_len = _canonical_rle_arrays(pairs)
        self.vals = vals
        self.counts = counts
        self.total_len = total_len
        self._hash: int | None = None

    def __len__(self) -> int:
        return self.total_len

    def digest_key(self) -> bytes:
        """Return a 32-byte SHA-256 digest uniquely identifying the packed canonical representation."""
        h = hashlib.sha256()
        h.update(self.counts.typecode.encode("ascii"))
        h.update(memoryview(self.vals))
        h.update(memoryview(self.counts))
        return h.digest()

    def value_at(self, index: int) -> float:
        """Return the logical float at 0-based ``index`` in ``O(len(counts))``."""
        if index < 0:
            index += self.total_len
        if index < 0 or index >= self.total_len:
            raise IndexError("RLE vector index out of range")
        pos = 0
        vals = self.vals
        counts = self.counts
        for i in range(len(counts)):
            pos += counts[i]
            if index < pos:
                return vals[i]
        raise IndexError("RLE vector index out of range")

    def top_mean(self, k: int) -> float:
        """Return IEEE-754 bit-exact ``float(sum(first_k_values) / min(k, total_len))``."""
        limit = min(k, self.total_len)
        if limit <= 0:
            raise ValueError("k must be positive")
        total = 0.0
        rem = limit
        vals = self.vals
        counts = self.counts
        for i in range(len(counts)):
            v = vals[i]
            c = counts[i]
            take = c if c < rem else rem
            for _ in range(take):
                total += v
            rem -= take
            if rem == 0:
                break
        return float(total / limit)

    def to_tuple(self) -> tuple[float, ...]:
        """Expand to a dense tuple of floats for legacy callers."""
        out: list[float] = []
        vals = self.vals
        counts = self.counts
        for i in range(len(counts)):
            out.extend([vals[i]] * counts[i])
        return tuple(out)

    def __lt__(self, other) -> bool:
        if not isinstance(other, _RleVector):
            return NotImplemented
        return _compare_rle_arrays(self.vals, self.counts, other.vals, other.counts) < 0

    def __le__(self, other) -> bool:
        if not isinstance(other, _RleVector):
            return NotImplemented
        return _compare_rle_arrays(self.vals, self.counts, other.vals, other.counts) <= 0

    def __gt__(self, other) -> bool:
        if not isinstance(other, _RleVector):
            return NotImplemented
        return _compare_rle_arrays(self.vals, self.counts, other.vals, other.counts) > 0

    def __ge__(self, other) -> bool:
        if not isinstance(other, _RleVector):
            return NotImplemented
        return _compare_rle_arrays(self.vals, self.counts, other.vals, other.counts) >= 0

    def __eq__(self, other) -> bool:
        if self is other:
            return True
        if not isinstance(other, _RleVector):
            return NotImplemented
        return (
            self.total_len == other.total_len
            and self.counts.typecode == other.counts.typecode
            and self.vals == other.vals
            and self.counts == other.counts
        )

    def __ne__(self, other) -> bool:
        eq = self.__eq__(other)
        return NotImplemented if eq is NotImplemented else not eq

    def __hash__(self) -> int:
        if self._hash is None:
            self._hash = hash((self.total_len, self.counts.typecode, self.digest_key()))
        return self._hash

    def __repr__(self) -> str:
        return f"_RleVector(total_len={self.total_len}, runs={len(self.vals)})"


def _reference_rle_arrays(reference, metric) -> tuple[array, array, int] | None:
    """Packed canonical RLE arrays of a reference record when it carries ``saturations_rle``."""
    if isinstance(reference, dict) and reference.get("saturations_rle") is not None:
        return _rle_at_arrays(reference, metric)
    return None


def _reference_rle_vec(reference, metric) -> _RleVector | None:
    """Compact ``_RleVector`` of a reference record when it carries ``saturations_rle``."""
    arrays = _reference_rle_arrays(reference, metric)
    return _RleVector(_arrays=arrays) if arrays is not None else None


def _reference_rle(reference, metric) -> tuple[tuple[float, int], ...] | None:
    """Canonical RLE of a reference record when it carries saturations_rle."""
    if isinstance(reference, dict) and reference.get("saturations_rle") is not None:
        return _rle_at(reference, metric)
    return None


def _vector_at(result, metric) -> tuple[float, ...]:
    """One instance's vector, refused unless produced at the precision the rule reads.

    The official order is read at a stated number of decimal places. This
    project measured that the six-place values cannot be recovered from the
    twelve-place output: among 47,784 entries there are values close to the
    truncation and not equal to it, in both directions. So the precision has to
    come from the checker (``--max-decimal-places``), and it travels with the
    vector rather than being assumed here.

    A vector of unknown precision is not comparable. An exact ``>`` over more
    places than the rule reads awards a win where the rule sees a tie -- and
    two solutions differing only from the seventh place is the ordinary case in
    floating-point solver output, not a corner one. Refused rather than rounded,
    because rounding a longer output to six places is exactly the derivation
    that was measured not to work.
    """
    want = metric.get("decimal_places")
    if isinstance(want, bool) or not isinstance(want, int) or want < 0:
        raise SolverCheckerError(
            "a " + LEXICOGRAPHIC_POOL + " metric must declare decimal_places: the official order is"
            " read at a stated precision, and the same vectors compared at another one are a"
            " different order")
    got = result.get("saturations_decimal_places")
    if isinstance(got, bool) or got != want:
        raise SolverCheckerError(
            "this solution's vector declares %r decimal places and the metric declares %r; the"
            " values at the rule's precision cannot be derived from a longer output, so the checker"
            " has to be asked for that precision" % (got, want))
    vector = expand_rle(result["saturations_rle"])
    # A declared length is checked, not carried. An encoding that lost entries
    # expands cleanly and then loses or wins a lexicographic comparison on the
    # wrong key, which no later measurement can distinguish from a genuine
    # result. Absent on sources whose checker does not report it.
    declared = result.get("saturations_length")
    if declared is not None:
        if isinstance(declared, bool) or not isinstance(declared, int) or declared < 0:
            raise SolverCheckerError("saturations_length must be a non-negative integer")
        if len(vector) != declared:
            raise SolverCheckerError(
                "the load vector expands to " + str(len(vector)) + " entries but declares "
                + str(declared))
    return vector


def _points_cap(metric) -> int:
    """``R``: the most points one instance can earn, declared and fixed for the run.

    The rules set it "at the start of each phase, according to the number of
    participants", and their example has 7 teams with R = 5 -- so R is not the
    participant count and ``max(0, R - nb)`` does bind. Deriving it from the
    pool would move the scale every time an attempt completes, which is what
    fixing R avoids. No default: a value chosen here would set the scale of
    every score the run reports.
    """
    cap = metric.get("points_cap")
    if isinstance(cap, bool) or not isinstance(cap, int) or cap < 1:
        raise SolverCheckerError(
            "a " + LEXICOGRAPHIC_POOL + " metric must declare points_cap (R in the rules): the most"
            " points one instance can earn, fixed for the run so the scale does not move as the"
            " pool grows. There is no default, because a value chosen here would set the scale of"
            " every score the run reports")
    return cap


#: The order the designation breaks a tie in, and whose rule each level is.
#: Only the first is the rules'; a receipt that did not separate them would let
#: a reader cite ours as official.
TIE_BREAK_ORDER = ("best_known_instances (rules 2.5.1)", "worst_instance_mlu (ours)",
                   "earlier attempt (ours)")


#: The baseline's name among contenders when it contends (``baseline_contends``).
#: Not an attempt id any broker issues, so it cannot collide with one.
BASELINE = "<baseline>"


def _attempt_details(pool) -> dict:
    """Every pool attempt's Host-private per-instance detail, by attempt id.

    Refused, never skipped, when one cannot be read. A skip would rank the
    remaining attempts against a smaller pool and designate one of them as
    though nothing were missing -- and this runs once, at the end of a run,
    where there is no later measurement to contradict it.
    """
    out = {}
    for item in pool:
        attempt_id = str((item or {}).get("attempt_id") or "")
        where = (item or {}).get("evaluation_run_dir")
        if not attempt_id or not where:
            raise SolverCheckerError(
                "a pool entry has no attempt id or no evaluation directory, so the final pool"
                " cannot be recomputed: " + repr(item))
        path = Path(where) / "private_instance_results.json"
        try:
            detail = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise SolverCheckerError(
                "cannot read attempt %s's per-instance detail at %s, so the final pool is"
                " incomplete and every recomputed score would be measured against the wrong pool:"
                " %s" % (attempt_id, path, error)) from error
        if not isinstance(detail, dict) or not detail:
            raise SolverCheckerError(
                "attempt %s's per-instance detail is not a mapping of instances" % attempt_id)
        out[attempt_id] = detail
    return out


def _head_to_head(vec_a, vec_b, instances) -> dict[str, int]:
    """Fixed-denominator head-to-head comparison over ``instances``."""
    wins = ties = losses = 0
    for name in instances:
        a = vec_a.get(name)
        b = vec_b.get(name)
        if a is None and b is None:
            ties += 1
        elif a is not None and b is None:
            wins += 1
        elif a is None and b is not None:
            losses += 1
        elif a < b:
            wins += 1
        elif a > b:
            losses += 1
        else:
            ties += 1
    return {"wins": wins, "ties": ties, "losses": losses}


_POOL_ATTEMPT_CACHE: OrderedDict[tuple[str, int, int, int, int], dict[str, tuple]] = OrderedDict()
_POOL_ATTEMPT_CACHE_LOCK = threading.Lock()
_POOL_ATTEMPT_CACHE_LIMIT = 64
_REF_RLE_INTERN: OrderedDict[bytes, _RleVector] = OrderedDict()
_REF_RLE_INTERN_LIMIT = 64


def _reclaim_memory() -> None:
    """Collect reference cycles and best-effort trim glibc arenas back to the OS on Linux."""
    gc.collect()
    if sys.platform != "linux":
        return
    try:
        libc = ctypes.CDLL("libc.so.6")
        trim = getattr(libc, "malloc_trim", None)
        if trim is not None:
            trim(0)
    except Exception:
        pass


def _intern_ref_vec(
    arrays: tuple[array, array, int],
    *,
    use_cache: bool = True,
    local_intern: dict[bytes, _RleVector] | None = None,
) -> _RleVector:
    vec = _RleVector(_arrays=arrays)
    key = vec.digest_key()
    if not use_cache:
        if local_intern is not None:
            hit = local_intern.get(key)
            if hit is not None:
                return hit
            local_intern[key] = vec
        return vec
    with _POOL_ATTEMPT_CACHE_LOCK:
        hit = _REF_RLE_INTERN.get(key)
        if hit is not None:
            _REF_RLE_INTERN.move_to_end(key)
            return hit
        _REF_RLE_INTERN[key] = vec
        _REF_RLE_INTERN.move_to_end(key)
        while len(_REF_RLE_INTERN) > _REF_RLE_INTERN_LIMIT:
            _REF_RLE_INTERN.popitem(last=False)
        return vec


def _cached_reference_vec(
    raw_ref,
    metric,
    *,
    use_cache: bool = True,
    local_intern: dict[bytes, _RleVector] | None = None,
) -> _RleVector | None:
    if not isinstance(raw_ref, dict) or raw_ref.get("saturations_rle") is None:
        return None
    arrays = _rle_at_arrays(raw_ref, metric)
    return _intern_ref_vec(arrays, use_cache=use_cache, local_intern=local_intern)


def _loads_json_bytes(raw: bytes):
    if _orjson is not None:
        try:
            return _orjson.loads(raw)
        except ValueError:
            pass
    return json.loads(raw.decode("utf-8"))


def _extract_pool_attempt(
    attempt_id: str,
    path: Path,
    metric,
    *,
    use_cache: bool = True,
    local_intern: dict[bytes, _RleVector] | None = None,
    local_raw_ref: dict[str, tuple[dict, _RleVector]] | None = None,
) -> dict[str, tuple]:
    """Load and validate one attempt's compact RLE per-instance data, optionally cached by file identity."""
    want = metric.get("decimal_places")
    if isinstance(want, bool) or not isinstance(want, int) or want < 0:
        raise SolverCheckerError(
            "a " + LEXICOGRAPHIC_POOL + " metric must declare decimal_places: the official order is"
            " read at a stated precision, and the same vectors compared at another one are a"
            " different order")
    try:
        resolved = os.path.abspath(path)
        st = path.stat()
    except OSError as error:
        raise SolverCheckerError(
            "cannot read attempt %s's per-instance detail at %s, so the final pool is"
            " incomplete and every recomputed score would be measured against the wrong pool:"
            " %s" % (attempt_id, path, error)) from error
    cache_key = (resolved, st.st_ino, st.st_mtime_ns, st.st_size, want)
    if use_cache:
        with _POOL_ATTEMPT_CACHE_LOCK:
            hit = _POOL_ATTEMPT_CACHE.get(cache_key)
            if hit is not None:
                _POOL_ATTEMPT_CACHE.move_to_end(cache_key)
                return hit
    try:
        detail = _loads_json_bytes(path.read_bytes())
    except (OSError, ValueError) as error:
        raise SolverCheckerError(
            "cannot read attempt %s's per-instance detail at %s, so the final pool is"
            " incomplete and every recomputed score would be measured against the wrong pool:"
            " %s" % (attempt_id, path, error)) from error
    if not isinstance(detail, dict) or not detail:
        raise SolverCheckerError(
            "attempt %s's per-instance detail is not a mapping of instances" % attempt_id)
    extracted: dict[str, tuple] = {}
    for name, entry in detail.items():
        if not isinstance(entry, dict):
            extracted[name] = (None, None, None, None)
            continue
        raw_ref = entry.get("reference")
        ref_vec = None
        if local_raw_ref is not None and isinstance(raw_ref, dict):
            prev_ref = local_raw_ref.get(name)
            if prev_ref is not None and prev_ref[0] == raw_ref:
                ref_vec = prev_ref[1]
        if ref_vec is None:
            ref_vec = _cached_reference_vec(
                raw_ref, metric, use_cache=use_cache, local_intern=local_intern,
            )
            if local_raw_ref is not None and ref_vec is not None and isinstance(raw_ref, dict):
                local_raw_ref[name] = (raw_ref, ref_vec)
        ref_obj = reference_objective(raw_ref) if ref_vec is not None else None
        measured = _is_measured(entry, _POOL_MODE)
        vec = _RleVector(_arrays=_rle_at_arrays(entry, metric)) if measured else None
        obj = float(entry["objective"]) if measured else None
        extracted[name] = (vec, obj, ref_vec, ref_obj)
    del detail
    if use_cache:
        with _POOL_ATTEMPT_CACHE_LOCK:
            _POOL_ATTEMPT_CACHE[cache_key] = extracted
            _POOL_ATTEMPT_CACHE.move_to_end(cache_key)
            while len(_POOL_ATTEMPT_CACHE) > _POOL_ATTEMPT_CACHE_LIMIT:
                _POOL_ATTEMPT_CACHE.popitem(last=False)
    return extracted


def _rank_contenders(attempt_ids, instances, vectors, objectives, order, baseline, cap,
                     *, baseline_contends=False):
    """Rank a contender subset on the exact same pool using official points + tie-breakers."""
    contenders = list(attempt_ids)
    include_baseline = bool(baseline_contends and baseline)
    if include_baseline:
        contenders.insert(0, BASELINE)
    points = {aid: 0.0 for aid in contenders}
    nb_of = {aid: {} for aid in contenders}
    beats_of = {aid: {} for aid in contenders}
    other_count_of = {aid: {} for aid in contenders}
    best_known = {aid: 0 for aid in contenders}

    n_contenders = len(contenders)
    for name in instances:
        vec_map = vectors[name]
        has_baseline = name in baseline
        measured: list[tuple] = []
        unmeasured_aids: list = []
        for aid in contenders:
            vec = vec_map[aid]
            if vec is None:
                unmeasured_aids.append(aid)
            else:
                measured.append((vec, aid))
        unmeasured_count = len(unmeasured_aids)
        extra_baseline = has_baseline and not include_baseline
        if extra_baseline:
            measured.append((baseline[name], None))
        measured.sort(key=lambda item: item[0])
        total_measured = len(measured)

        for aid in unmeasured_aids:
            nb_of[aid][name] = None
            beats_of[aid][name] = 0
            other_count_of[aid][name] = (n_contenders - 1) + (1 if (extra_baseline and aid != BASELINE) else 0)

        idx = 0
        strictly_better = 0
        while idx < total_measured:
            group_vec = measured[idx][0]
            end = idx + 1
            while end < total_measured and measured[end][0] == group_vec:
                end += 1
            strictly_worse = total_measured - end
            beats_val = strictly_worse + unmeasured_count
            pts_val = max(0, cap - strictly_better)
            unbeaten_inc = 1 if strictly_better == 0 else 0
            for pos in range(idx, end):
                aid = measured[pos][1]
                if aid is None:
                    continue
                nb_of[aid][name] = strictly_better
                beats_of[aid][name] = beats_val
                other_count_of[aid][name] = (n_contenders - 1) + (1 if (extra_baseline and aid != BASELINE) else 0)
                points[aid] += pts_val
                best_known[aid] += unbeaten_inc
            strictly_better += end - idx
            idx = end

    def key(aid):
        worst = max(objectives[aid]) if objectives[aid] else float("inf")
        return (-points[aid], -best_known[aid], worst, order[aid])

    ranked = sorted(contenders, key=key)
    return ranked, points, nb_of, beats_of, other_count_of, best_known, key


def rescore_pool_fast(
    pool,
    metric,
    *,
    baseline_contends=False,
    include_head_to_head=True,
    use_cache: bool = True,
):
    """Fast exact RLE-based pool rescoring matching :func:`designate_by_pool_rank` bit-for-bit."""
    entries = [item for item in pool if item]
    if not entries:
        return None
    cap = _points_cap(metric)
    local_intern: dict[bytes, _RleVector] | None = {} if not use_cache else None
    local_raw_ref: dict[str, tuple[dict, _RleVector]] = {}
    details = {}
    order = {}
    for index, item in enumerate(entries):
        attempt_id = str((item or {}).get("attempt_id") or "")
        where = (item or {}).get("evaluation_run_dir")
        if not attempt_id or not where:
            raise SolverCheckerError(
                "a pool entry has no attempt id or no evaluation directory, so the final pool"
                " cannot be recomputed: " + repr(item))
        details[attempt_id] = _extract_pool_attempt(
            attempt_id,
            Path(where) / "private_instance_results.json",
            metric,
            use_cache=use_cache,
            local_intern=local_intern,
            local_raw_ref=local_raw_ref,
        )
        order[attempt_id] = index

    instances = sorted({name for detail in details.values() for name in detail})
    vectors: dict = {name: {} for name in instances}
    baseline: dict = {}
    reference_from: dict = {}
    objectives: dict = {aid: [] for aid in details}
    baseline_objectives: dict = {}
    for aid, detail in details.items():
        for name in instances:
            item = detail.get(name)
            if item is None:
                vectors[name][aid] = None
                continue
            vec, obj, ref_vec, ref_obj = item
            if ref_vec is not None:
                known = baseline.get(name)
                if known is None:
                    baseline[name], reference_from[name] = ref_vec, aid
                    baseline_objectives[name] = ref_obj
                elif ref_vec is not known and ref_vec != known:
                    raise SolverCheckerError(
                        "two attempts were scored against different references for " + name
                        + " (" + str(reference_from[name]) + " and " + str(aid) + "), so their"
                        " points are not comparable and this pool cannot designate. The"
                        " references are pinned by the source manifest, so this means the pool"
                        " spans two sources rather than that one attempt is wrong")
            vectors[name][aid] = vec
            if vec is not None and obj is not None:
                objectives[aid].append(obj)

    if baseline:
        for name in instances:
            vectors[name][BASELINE] = baseline.get(name)
        objectives[BASELINE] = list(baseline_objectives.values())
        order[BASELINE] = -1

    ranked, points, nb_of, beats_of, other_count_of, best_known, key = _rank_contenders(
        list(details), instances, vectors, objectives, order, baseline, cap,
        baseline_contends=baseline_contends,
    )
    winner = ranked[0]
    used = "none"
    if len(ranked) > 1:
        first, second = key(winner), key(ranked[1])
        for index, label in enumerate(("points", "best_known_instances", "worst_instance_mlu",
                                       "earlier_attempt")):
            if first[index] != second[index]:
                used = "none" if label == "points" else label
                break

    pool_share_by_attempt = {
        aid: aggregate_scores(
            [
                float(metric["infeasible_score"])
                if vectors[name][aid] is None
                else (beats_of[aid][name] / other_count_of[aid][name]
                      if other_count_of[aid][name] else 0.0)
                for name in instances
            ],
            metric,
        )
        for aid in ranked
    }
    rank_by_attempt = {aid: idx + 1 for idx, aid in enumerate(ranked)}
    out = {
        "attempt_id": None if winner == BASELINE else winner,
        **({"baseline_leads": winner == BASELINE} if baseline_contends else {}),
        "points_cap": cap,
        "pool_at_final": len(details) + (1 if baseline else 0),
        "official_points_final": points[winner],
        "best_known_final": best_known[winner],
        "nb_final_by_instance": {name: value for name, value in nb_of[winner].items()
                                 if value is not None},
        "beats_final_by_instance": dict(beats_of[winner]),
        "points_final_by_attempt": dict(points),
        "best_known_by_attempt": dict(best_known),
        "score_at_submit_by_attempt": {str(item["attempt_id"]): item.get("score")
                                       for item in entries},
        "pool_share_by_attempt": pool_share_by_attempt,
        "rank_by_attempt": rank_by_attempt,
        "tie_break_order": list(TIE_BREAK_ORDER),
        "tie_break_used": used,
        "why_different": (
            "the score recorded when an attempt was submitted was measured against the pool as it"
            " was then; this one is measured against all %d participants. R is fixed, so the two"
            " are on the same scale, but they are not the same measurement and neither bounds the"
            " other: a member that is better lowers a score and one that is worse does not raise"
            " it under this form" % (len(details) + (1 if baseline else 0))),
    }
    if not include_head_to_head:
        return out

    attempt_vectors = {aid: {name: vectors[name][aid] for name in instances} for aid in details}
    if baseline:
        baseline_vec_map = {name: baseline.get(name) for name in instances}
        vs_reference_by_attempt = {
            aid: _head_to_head(attempt_vectors[aid], baseline_vec_map, instances)
            for aid in details
        }
        n_instances = len(instances)
        vs_reference_win_rate_by_attempt = {
            aid: (h2h["wins"] / n_instances if n_instances else 0.0)
            for aid, h2h in vs_reference_by_attempt.items()
        }
    else:
        baseline_vec_map = {}
        vs_reference_by_attempt = {}
        vs_reference_win_rate_by_attempt = {}

    current_designated = winner if winner != BASELINE else next((a for a in ranked if a != BASELINE), None)
    ordered_aids = list(details)
    vs_designated_by_attempt = {}
    for aid in details:
        if aid != current_designated and current_designated is not None:
            opponent_vec = attempt_vectors[current_designated]
        else:
            prior_aids = (
                ordered_aids[:-1]
                if aid == ordered_aids[-1]
                else [other_aid for other_aid in ordered_aids if other_aid != aid]
            )
            if prior_aids:
                prior_ranked, *_ = _rank_contenders(
                    prior_aids, instances, vectors, objectives, order, baseline, cap,
                    baseline_contends=True,
                )
                prior_winner = prior_ranked[0]
                opponent_vec = baseline_vec_map if prior_winner == BASELINE else attempt_vectors[prior_winner]
            elif baseline:
                opponent_vec = baseline_vec_map
            else:
                opponent_vec = None
        if opponent_vec is not None:
            vs_designated_by_attempt[aid] = _head_to_head(attempt_vectors[aid], opponent_vec, instances)

    out["vs_reference_by_attempt"] = vs_reference_by_attempt
    out["vs_reference_win_rate_by_attempt"] = vs_reference_win_rate_by_attempt
    out["vs_designated_by_attempt"] = vs_designated_by_attempt
    return out


def designate_by_pool_rank(pool, metric, *, baseline_contends=False):
    """The attempt to designate, by recomputing ``max(0, R - nb)`` over the final pool.

    ``nb`` is recounted here against *every* completed attempt, so all of them
    are ranked on the same basis. An attempt is not its own opponent; the
    baseline is one, and it needs no separate source because each attempt's
    detail file records the reference it was scored against.

    An instance an attempt has no measurable solution for scores 0 for that
    attempt (the rules: 0 if the solution is infeasible or missing), and such a
    solution is never strictly better than anyone's, so it raises nobody's
    ``nb``.

    Ties are broken by :data:`TIE_BREAK_ORDER`: the rules' own key first -- the
    number of instances where nobody did strictly better -- then two of ours.
    The last of ours is the earlier attempt, so the same pool designates the
    same attempt twice.

    Returns None for an empty pool, which lets the platform fall back and
    record that it did, rather than inventing a candidate out of no attempts.

    ``baseline_contends`` ranks the baseline as a contender too, earliest of
    all, so that an attempt only leads if it is ahead of the baseline as well:
    that is what ``improved`` asks (``EvalBroker._pool_improved``). When the
    baseline leads, ``attempt_id`` is None and ``baseline_leads`` is True. A
    final designation never passes it: it has to name an attempt.
    """
    return rescore_pool_fast(pool, metric, baseline_contends=baseline_contends, include_head_to_head=True)


def _pool_points(result, pool, metric) -> float:
    """This instance's at-submit score: the share of the pool this solution strictly beats.

    ``#members strictly worse than this solution / |pool|``, in [0, 1] -- the
    form decided on 2026-11-26 (design-tasr26-official-metric-20261126.md). The
    rules' ``max(0, R - nb)`` below is kept for the designation
    (:func:`designate_by_pool_rank`), where the pool is every attempt; scored at
    submit it was flat at the top by construction: the baseline, ranked against
    its own vector, got R, and so did every candidate nothing in the pool beat,
    whether it tied the baseline or beat it on every instance -- smoke
    tasr26offsmoke-20261128i scored 60 for the baseline and for two candidates
    strictly better on 9 of 12 instances, and ``improved`` could never fire.
    Counting what this solution beats gives the baseline 0 (it beats nothing in
    a pool of itself) and a candidate one per instance it beats it on.

    The rest of this docstring is the rules' definition, which the
    designation applies:

    This instance's points: ``max(0, R - nb)``, the rules' own definition.

    ``nb`` is the number of pool members whose solution is **strictly better**.
    Strictly better means a lexicographically smaller load vector: λ(i) is the
    i-th *largest* load, the checker returns the loads sorted decreasing, and
    lower load is better. A tie is not strictly better, so **a tie costs
    nothing** -- which is the whole difference from counting the members this
    solution beats. Those two counts differ by exactly the number of ties, and
    the runs this serves submitted one solution many times over, so their pool
    is mostly ties with themselves.

    ``R`` is declared and fixed for the run, never derived from the pool. The
    rules set it "at the start of each phase, according to the number of
    participants", and their example has 7 teams with R = 5 -- so R is not the
    participant count, and ``max(0, ...)`` does bind. A pool-derived R would
    make the scale move every time an attempt completes, which is what fixing R
    avoids.

    A member whose solution is not measurable can never be strictly better, so
    it never raises ``nb``; and with R declared there is no denominator for it
    to change either. That is why dropping such an entry from the pool, as
    :func:`pool_vectors` does, changes no score.

    Source: rules PDF §2.5.1. The text extraction is in this group's shared
    notes as ``reference-roadef2026-rules-sections.md``, whose first line
    carries the official URL. It is an extraction, not the PDF.

    One modelling choice here is ours and not the rules': the rules count
    *teams*, one solution each, and this treats each attempt of one run as a
    team. That mapping is what makes the pool grow at all -- in the rules the
    number of teams is fixed.
    """
    cap = _points_cap(metric)
    members = tuple(pool)
    if not members:
        raise SolverCheckerError(
            "a " + LEXICOGRAPHIC_POOL + " score has no pool to rank against. With R declared, an"
            " empty pool means nb = 0, which is full marks -- so a pool that failed to load would"
            " score every attempt at the maximum and make the selection between them meaningless."
            " The baseline is always meant to be a member")
    # ``cap`` is still read, so a pool metric without R is refused here as
    # before: the designation needs it, and a run should not find that out at
    # its end.
    del cap
    if all(isinstance(other, _RleVector) for other in members):
        mine_rle = _RleVector(_arrays=_rle_at_arrays(result, metric))
        beaten = sum(1 for other in members if other > mine_rle)
        return beaten / len(members)
    if any(isinstance(other, _RleVector) for other in members):
        mine_rle = _RleVector(_arrays=_rle_at_arrays(result, metric))
        beaten = sum(
            1 for other in members
            if (other > mine_rle if isinstance(other, _RleVector)
                else _diff_rle_and_dense(mine_rle, tuple(other))[0] < 0)
        )
        return beaten / len(members)
    mine = _vector_at(result, metric)
    beaten = sum(1 for other in members if tuple(other) > mine)
    return beaten / len(members)


def _reference_vector(reference, metric):
    """The baseline's own vector for one instance, when the references carry one.

    References were plain numbers before this score existed and still may be,
    and a number carries no vector -- so there the baseline is simply not a
    pool member, rather than a member with an unreadable solution.
    """
    if isinstance(reference, dict) and reference.get("saturations_rle") is not None:
        return _vector_at(reference, metric)
    return None


def pool_vectors(run_dir, ids, baseline=None, metric=None) -> dict:
    """Each instance's pool: the baseline, then every attempt scored beside this one.

    The pool is not new state to keep. Every completed evaluation already wrote
    its own per-instance detail, Host-private, in its own directory beside this
    one under ``evaluation_runs/<attempt_id>/`` -- so the attempts *are* the
    pool, and a second place to keep it would be a second truth to hold
    consistent with this one. There is also nowhere there to put one:
    ``EvalBroker._restore_state`` requires every directory under
    ``evaluation_runs/`` to carry a saved attempt identity.

    A detail file that cannot be read belongs to an evaluation that has not
    finished writing it, which is an attempt that has not completed -- not a
    member of the pool under the official rule. So skipping it *is* the rule
    rather than a tolerated loss, and the member count travels onto the
    receipt, which makes the skip visible instead of silent.

    One level of sibling directories, never a walk of the run tree: that tree
    is live while this reads it.
    """
    mode = metric if metric is not None else _POOL_MODE
    found: dict = {name: [] for name in ids}
    for name in ids:
        vector = _reference_vector((baseline or {}).get(name), mode)
        if vector is not None:
            found[name].append(vector)
    root, mine = Path(run_dir).parent, Path(run_dir).name
    try:
        siblings = sorted(p for p in root.iterdir() if p.is_dir() and p.name != mine)
    except OSError:
        return {name: tuple(values) for name, values in found.items()}
    for directory in siblings:
        try:
            detail = json.loads((directory / "private_instance_results.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(detail, dict):
            continue
        for name in ids:
            entry = detail.get(name)
            if isinstance(entry, dict) and _is_measured(entry, _POOL_MODE):
                # A member at another precision is refused, not skipped: a
                # skip would quietly shrink the pool every score is divided by,
                # while the mismatch means this run's protocol is not the one
                # that produced it.
                found[name].append(_vector_at(entry, mode))
    return {name: tuple(values) for name, values in found.items()}


def _pool_rle_vectors(run_dir, ids, baseline=None, metric=None) -> dict[str, tuple[_RleVector, ...]]:
    """Compact ``_RleVector`` counterpart of :func:`pool_vectors` avoiding dense expansion."""
    mode = metric if metric is not None else _POOL_MODE
    found: dict[str, list[_RleVector]] = {name: [] for name in ids}
    for name in ids:
        vector = _reference_rle_vec((baseline or {}).get(name), mode)
        if vector is not None:
            found[name].append(vector)
    root, mine = Path(run_dir).parent, Path(run_dir).name
    try:
        siblings = sorted(p for p in root.iterdir() if p.is_dir() and p.name != mine)
    except OSError:
        return {name: tuple(values) for name, values in found.items()}
    for directory in siblings:
        try:
            detail = _loads_json_bytes((directory / "private_instance_results.json").read_bytes())
        except (OSError, ValueError):
            continue
        if not isinstance(detail, dict):
            continue
        for name in ids:
            entry = detail.get(name)
            if isinstance(entry, dict) and _is_measured(entry, _POOL_MODE):
                found[name].append(_RleVector(_arrays=_rle_at_arrays(entry, mode)))
        del detail
    return {name: tuple(values) for name, values in found.items()}


def pool_feedback_context(run_dir, ids, results, references, metric, *, protocol=None, _compact: bool = False) -> dict:
    """Build Host-side comparison vectors and best-seen objectives for ``instance_rows``.

    Enumerates completed candidate sibling directories under ``run_dir.parent``
    (explicitly ignoring ``ref-*`` reference directories so baseline runs never
    impersonate candidates), determines the comparison champion with the same
    entering/current-designated rule as :func:`designate_by_pool_rank`, and
    computes ``best_seen_by_instance`` across baseline + prior candidates +
    current candidate.
    """
    cap = _points_cap(metric)
    root, mine_name = Path(run_dir).parent, Path(run_dir).name
    def _results_mtime_ns(results_path: Path) -> int:
        try:
            return results_path.stat().st_mtime_ns
        except OSError:
            return 0

    candidates: list[tuple[int, str, Path]] = []
    try:
        entries = list(root.iterdir())
    except OSError:
        entries = []
    for p in entries:
        try:
            if p.is_symlink() or not p.is_dir() or p.name == mine_name or p.name.startswith("ref-"):
                continue
            if (p / "finalization_error.json").exists():
                continue
            results_path = p / "private_instance_results.json"
            if results_path.is_symlink():
                continue
            candidates.append((_results_mtime_ns(results_path), p.name, results_path))
        except OSError:
            continue
    candidates.sort(key=lambda item: (item[0], item[1]))

    sib_extracted: dict[str, dict[str, tuple]] = {}
    for _, sib_name, results_path in candidates:
        try:
            extracted = _extract_pool_attempt(
                sib_name, results_path, metric, use_cache=True,
            )
        except SolverCheckerError:
            continue
        if extracted:
            sib_extracted[sib_name] = extracted

    instances = list(ids)
    vectors: dict = {name: {} for name in instances}
    baseline: dict = {}
    baseline_objectives: dict = {}
    all_aids = list(sib_extracted) + [mine_name]
    objectives: dict = {aid: [] for aid in all_aids}
    direction = _instance_objective_direction(protocol or {})
    best_seen_by_instance: dict = {}

    for name in instances:
        best_vals: list[float] = []
        if name in references:
            ref_obj = reference_objective(references[name])
            baseline_objectives[name] = ref_obj
            best_vals.append(ref_obj)
            ref_vec = _reference_rle_vec(references[name], metric)
            if ref_vec is not None:
                baseline[name] = ref_vec
        for aid, detail in sib_extracted.items():
            item = detail.get(name)
            if item is None:
                vectors[name][aid] = None
                continue
            vec, obj, _, _ = item
            vectors[name][aid] = vec
            if vec is not None and obj is not None:
                best_vals.append(obj)
                objectives[aid].append(obj)
        mine_entry = results.get(name)
        if not isinstance(mine_entry, dict):
            vectors[name][mine_name] = None
        else:
            feasible = mine_entry.get("feasible") is True
            obj = mine_entry.get("objective")
            if feasible and not isinstance(obj, bool) and isinstance(obj, (int, float)) and math.isfinite(obj):
                best_vals.append(float(obj))
            if _is_measured(mine_entry, _POOL_MODE):
                try:
                    vectors[name][mine_name] = _RleVector(_arrays=_rle_at_arrays(mine_entry, metric))
                except SolverCheckerError:
                    vectors[name][mine_name] = None
                else:
                    if not isinstance(obj, bool) and isinstance(obj, (int, float)) and math.isfinite(obj):
                        objectives[mine_name].append(float(obj))
            else:
                vectors[name][mine_name] = None
        if best_vals:
            best_seen_by_instance[name] = float(min(best_vals) if direction == "minimize" else max(best_vals))

    order = {aid: idx for idx, aid in enumerate(all_aids)}
    if baseline:
        for name in instances:
            vectors[name][BASELINE] = baseline.get(name)
        objectives[BASELINE] = list(baseline_objectives.values())
        order[BASELINE] = -1

    ranked, *_ = _rank_contenders(
        all_aids, instances, vectors, objectives, order, baseline, cap, baseline_contends=True,
    )
    winner = ranked[0]
    current_designated = winner if winner != BASELINE else next((a for a in ranked if a != BASELINE), None)
    prior_aids = [aid for aid in all_aids if aid != mine_name]
    if mine_name != current_designated and current_designated is not None:
        opponent = current_designated
    elif prior_aids:
        prior_ranked, *_ = _rank_contenders(
            prior_aids, instances, vectors, objectives, order, baseline, cap, baseline_contends=True,
        )
        opponent = prior_ranked[0]
    elif baseline:
        opponent = BASELINE
    else:
        opponent = None

    if opponent is not None:
        if _compact:
            comparison_vectors = {name: vectors[name].get(opponent) for name in instances}
        else:
            comparison_vectors = {
                name: (vectors[name][opponent].to_tuple()
                       if isinstance(vectors[name].get(opponent), _RleVector)
                       else vectors[name].get(opponent))
                for name in instances
            }
    else:
        comparison_vectors = {}
    return {
        "comparison_vectors": comparison_vectors,
        "best_seen_by_instance": best_seen_by_instance,
    }


def rescore_arms_symmetrically(arms, metric) -> dict:
    """Each final-protocol arm's score against the other arms only, order-free.

    ``arms`` maps a label to the evaluation directory of one measurement of
    it; every label is one repeat's arm. The final protocol measures its arms
    one after another, so the in-order score of the first arm never saw the
    second: under the pool score the baseline, measured first, is ranked
    against itself alone. This ranks every arm against all the others: per
    instance, ``#other arms strictly beaten / #other arms``, summed (by the
    metric's own aggregate). A measured solution beats a missing or infeasible
    one; a missing one beats nobody and scores 0 there.

    With two arms this is "instances where the selected strictly beats the
    baseline" against "instances where the baseline strictly beats the
    selected" -- the comparison the held-out number exists to make.
    """
    labels = sorted(arms)
    if len(labels) < 2:
        raise SolverCheckerError("a symmetric rescore needs at least two arms; got " + repr(labels))
    vectors: dict[str, dict[str, _RleVector | None]] = {}
    instance_set: set[str] = set()
    for label in labels:
        path = Path(arms[label]) / "private_instance_results.json"
        try:
            detail = _loads_json_bytes(path.read_bytes())
        except (OSError, ValueError) as error:
            raise SolverCheckerError("cannot read arm %s's per-instance detail at %s: %s"
                                     % (label, path, error)) from None
        if not isinstance(detail, dict):
            raise SolverCheckerError("cannot read arm %s's per-instance detail at %s: not a mapping"
                                     % (label, path))
        label_vecs: dict[str, _RleVector | None] = {}
        for name, entry in detail.items():
            if not isinstance(entry, dict):
                continue
            instance_set.add(name)
            if _is_measured(entry, _POOL_MODE):
                label_vecs[name] = _RleVector(_arrays=_rle_at_arrays(entry, metric))
            else:
                label_vecs[name] = None
        del detail
        vectors[label] = label_vecs
    instances = sorted(instance_set)
    for label in labels:
        for name in instances:
            vectors[label].setdefault(name, None)
    out = {}
    for label in labels:
        per_instance = []
        for name in instances:
            mine = vectors[label][name]
            if mine is None:
                per_instance.append(float(metric["infeasible_score"]))
                continue
            others = [vectors[other][name] for other in labels if other != label]
            beaten = sum(1 for other in others if other is None or other > mine)
            per_instance.append(beaten / len(others))
        out[label] = aggregate_scores(per_instance, metric)
    return out


def primary_ceiling(metric, n_instances):
    """The most a split of ``n_instances`` can score under ``metric``, or None.

    Known for the pool score only: at most one per instance (every member
    beaten). The gap, ratio and objective modes have no ceiling a candidate is
    known to be able to reach.
    """
    if metric.get("score") == LEXICOGRAPHIC_POOL and metric.get("aggregate") == "sum":
        return float(n_instances)
    return None


def score_direction(metric) -> str:
    """Which way one score mode's number points: ``"minimize"`` or ``"maximize"``.

    The gap, ratio and primal-gap modes are built so that lower is better
    whatever the problem's own direction -- :func:`instance_score` subtracts
    the reference the right way round for a maximised problem. Two modes are
    not: an ``objective`` score is the problem's own number, so it points the
    way the problem does, and a ``lexicographic_pool`` score is points
    (``_pool_points``: R minus the pool members strictly better), more of
    which is better. Saying "lower is better" for every mode, as the target
    did, inverted the broker's stop, ``improved`` and best-scored order for
    those two.
    """
    if metric["score"] == LEXICOGRAPHIC_POOL:
        return "maximize"
    if metric["score"] == "objective":
        return str(metric["objective"])
    return "minimize"


def instance_score(result, reference, metric, pool=()):
    """One instance's score; infeasible, missing or timed-out results get the configured penalty.

    ``pool`` is the other solutions this instance is ranked against, and
    only ``lexicographic_pool`` reads it. Every other mode scores a
    candidate against ``reference`` alone, so for those the default empty
    pool is the whole story and every existing caller stays correct.
    """
    penalty = float(metric["infeasible_score"])
    if not _is_measured(result, metric):
        return penalty
    mode = metric["score"]
    if mode == LEXICOGRAPHIC_POOL:
        return _pool_points(result, pool, metric)
    objective, reference = float(result["objective"]), reference_objective(reference)
    if mode == "primal_gap":
        if objective == reference:
            return 0.0
        if objective * reference < 0:
            return min(penalty, 1.0)
        return min(penalty, abs(objective - reference) / max(abs(objective), abs(reference)))
    if mode == "ratio":
        if reference == 0:
            raise SolverCheckerError("ratio scores need a nonzero reference value")
        return min(penalty, objective / reference)
    if mode == "objective":
        # The problem's own number, so the reference is not consulted. The
        # penalty still has to be the worse side: a feasible result may never
        # score worse than an infeasible one.
        return min(penalty, objective) if metric["objective"] == "minimize" else max(penalty, objective)
    scale = max(abs(reference), float(metric.get("scale_floor", 1e-9)))
    gap = (objective - reference) / scale if metric["objective"] == "minimize" else (reference - objective) / scale
    return min(penalty, gap)


#: Why an instance has no checked result, as :meth:`SolverCheckerRunner._check`
#: words it, and the outcome class that is (``multivac_rsi.outcome_classes``).
_UNCHECKED_OUTCOME = {"timeout": outcome_classes.TIMEOUT, "no_output": outcome_classes.NO_SUBMISSION,
                      "exit_code": outcome_classes.ERROR, "checker_failed": outcome_classes.ERROR}


def instance_outcome(result, metric=None):
    """One instance's outcome class, from the same result :func:`instance_score` reads.

    ``scored`` exactly where :func:`instance_score` measures rather than
    penalises, which is why both read :func:`_is_measured` and neither states
    the condition itself. Otherwise the reason says which: the solver ran out
    of time, wrote nothing, exited nonzero, or crashed or stalled the checker;
    any other reason is the checker's own word for an answer it rejected.

    ``metric`` decides what counts as measured, and is optional because
    ``plan_harness_backend`` asks with the result alone -- without it this
    reports exactly what it always did.
    """
    if _is_measured(result, metric):
        return outcome_classes.SCORED
    return _UNCHECKED_OUTCOME.get(result.get("reason"), outcome_classes.REJECTED)


def checker_only_files(instance, patterns):
    """Instance-relative paths under ``instance`` that match a ``checker_only`` glob."""
    instance = Path(instance)
    return sorted(rel for rel in (p.relative_to(instance).as_posix() for p in instance.rglob("*") if p.is_file())
                  if any(fnmatch.fnmatchcase(rel, pattern) for pattern in patterns))


def solver_view(instance, patterns, into):
    """What a solver lease may receive of one instance: a copy without its checker-only files.

    Returns ``instance`` itself when nothing is declared checker-only. The copy
    is checked after it is written, so a pattern that misses a nested file
    cannot pass silently.
    """
    instance, into = Path(instance), Path(into)
    if not patterns:
        return instance

    def ignore(folder, names):
        base = Path(folder).relative_to(instance)
        return [name for name in names if (Path(folder) / name).is_file()
                and any(fnmatch.fnmatchcase((base / name).as_posix(), pattern) for pattern in patterns)]
    if into.exists():
        shutil.rmtree(into)
    shutil.copytree(instance, into, ignore=ignore)
    if checker_only_files(into, patterns):
        raise SolverCheckerError("a checker-only file survived the solver view of " + instance.name)
    return into


def _substitute(argv, values):
    out = []
    for token in argv:
        for key, value in values.items():
            token = token.replace("{" + key + "}", str(value))
        out.append(token)
    return out


def _last_json(stdout):
    for line in reversed(stdout.splitlines()):
        line = line.strip()
        if line.startswith("{"):
            try:
                value = json.loads(line)
            except ValueError:
                return None
            return value if isinstance(value, dict) else None
    return None


#: Fresh leases one evaluator lease may take after the first, set here rather
#: than read from the run's ``lease_ready_retries`` (which also governs train and
#: deploy leases). With the protocol's default ``ready_timeout_s`` of 3600 the
#: worst wall one evaluator lease costs is (1 + 1) x 3600 = 7200 s -- what a
#: single wait cost before a placed lease that never came up was replaced at
#: all (acc11o-1126a). The run's default of 2 would make that 3 x 3600.
EVALUATION_LEASE_READY_RETRIES = 1
_EXEC_RETRY_DELAYS_S = (0.5, 1.5)


class SolverCheckerRunner:
    """Runs a frozen solver and the checker in separate Host-requested leases."""

    def __init__(self, host, protocol, *, splits_root, checker_root):
        self.host, self.protocol = host, thaw_json(protocol)
        self.splits_root, self.checker_root = Path(splits_root), Path(checker_root)
        self._lock = threading.RLock()

    def __call__(self, candidate, *, split, run_dir):
        # Evaluations share one evaluator Host; run them one at a time.
        with self._lock:
            return self._run(Path(candidate), split=split, run_dir=Path(run_dir))

    def _verify_split(self, split):
        from multivac_rsi.artifacts import path_identity
        expected = self.protocol["splits"].get(split)
        if not expected:
            raise SolverCheckerError("split is not part of the frozen protocol: " + str(split))
        root = self.splits_root / split
        actual = {item.name: path_identity(item)["sha256"] for item in sorted(root.iterdir())}
        if actual != expected:
            raise SolverCheckerError("frozen instances changed after authority freeze")
        if path_identity(self.checker_root)["sha256"] != self.protocol["checker_sha256"]:
            raise SolverCheckerError("frozen checker changed after authority freeze")
        return root, sorted(expected)

    def _exec_with_retry(self, compute, lease, argv, *, timeout_s, instance, operation,
                         error_message, cleanup_argv=None):
        total_attempts = 1 + len(_EXEC_RETRY_DELAYS_S)
        last_result = None
        last_error = None
        for attempt in range(total_attempts):
            try:
                result = compute.exec(lease, argv, timeout_s=timeout_s)
            except BackendError as error:
                last_error = error
                last_result = None
            else:
                last_error = None
                last_result = result
                if result.ok:
                    return result
            if attempt < len(_EXEC_RETRY_DELAYS_S):
                delay = _EXEC_RETRY_DELAYS_S[attempt]
                self.host.trajectory_journal().append(
                    "solver_checker_exec_retry",
                    lease_id=str(lease),
                    instance=instance,
                    operation=operation,
                    attempt=attempt + 1,
                    max_attempts=total_attempts,
                    delay_s=delay,
                    exit_code=getattr(last_result, "exit_code", None),
                    timed_out=getattr(last_result, "timed_out", None),
                    error=str(last_error)[:256] if last_error is not None else None,
                    initiator="evaluation_plugin",
                )
                if cleanup_argv is not None:
                    try:
                        compute.exec(lease, cleanup_argv, timeout_s=timeout_s)
                    except BackendError:
                        pass
                if delay > 0:
                    time.sleep(delay)
        if last_error is not None:
            raise BackendError(
                f"{error_message} (instance={instance}, attempts={total_attempts}, error={str(last_error)[:256]})"
            ) from last_error
        exit_code = getattr(last_result, "exit_code", None)
        timed_out = getattr(last_result, "timed_out", None)
        stderr_tail = str(getattr(last_result, "stderr", "") or "").strip()[-256:]
        stdout_tail = str(getattr(last_result, "stdout", "") or "").strip()[-256:]
        parts = [f"instance={instance}", f"attempts={total_attempts}", f"exit_code={exit_code}"]
        if timed_out:
            parts.append("timed_out=True")
        if stderr_tail:
            parts.append(f"stderr={stderr_tail!r}")
        if stdout_tail:
            parts.append(f"stdout={stdout_tail!r}")
        raise BackendError(f"{error_message} ({', '.join(parts)})")

    def _lease(self, compute, resources, timeout_s, label):
        # A lease that dies before READY, or was placed and never came up by
        # ``ready_timeout_s``, is replaced by a fresh one, once
        # (:data:`EVALUATION_LEASE_READY_RETRIES`): nothing of the candidate ran
        # on it, so this evaluation -- one handle, one receipt -- simply
        # continues on the replacement. When both fail the ``LeaseNotReady`` it
        # raises is classified as an infrastructure failure.
        lease = compute.request_ready(LeaseSpec(Role.HEVAL, self.protocol["image"], int(timeout_s), gpu=0,
            cpu=resources["cpu"], mem_gb=resources["mem_gb"], disk_gb=resources["disk_gb"], label=label),
            timeout_s=self.protocol["ready_timeout_s"], retries=EVALUATION_LEASE_READY_RETRIES)
        return lease

    def _launch(self, compute, lease, name):
        """Run the solver on the one staged instance; its processes are gone when this returns."""
        solver = self.protocol["solver"]
        hard = solver["time_limit_s"] + solver["grace_s"]
        argv = _substitute(solver["argv"], {"solver": "/job/solver", "instance": "/job/instances/" + name,
            "output": "/job/out/" + name + "/" + solver["output"], "time_limit_s": solver["time_limit_s"],
            "threads": solver["threads"]})
        env = {"RSI_TIME_LIMIT_S": str(solver["time_limit_s"]), "OMP_NUM_THREADS": str(solver["threads"])}
        result = compute.exec(lease, [*_LAUNCH, "/job/logs/" + name + ".stdout", "/job/logs/" + name + ".stderr",
                                      str(hard), *argv], timeout_s=hard + _INSTANCE_OVERHEAD_S, env=env)
        report = _last_json(result.stdout)
        if not report or report.get("launcher") != "solver-checker" or result.timed_out:
            # A solver that kills or stalls its launcher loses the evaluation, as a broken unit would.
            raise BackendError("the solver launcher gave no report for an instance")
        if report.get("subreaper") is not True:
            raise BackendError("the solver lease cannot keep solver processes below their launcher")
        if report.get("left"):
            raise EvaluationExecutionError("solver processes survived the end of their instance", kind="candidate")
        duration = report.get("duration_s")
        # The solver has time_limit_s; grace_s only bounds how long a late solver is waited for.
        timed_out = (report.get("hard_timeout") is True or not isinstance(duration, (int, float))
                     or duration > solver["time_limit_s"] + solver["overrun_s"])
        return report, {"exit_code": report.get("exit_code"), "timed_out": timed_out, "duration_s": duration,
                        "killed_processes": report.get("killed", 0)}

    def _solve(self, compute, candidate, split_root, ids, split, run_dir):
        solver = self.protocol["solver"]
        per_instance = solver["time_limit_s"] + solver["grace_s"] + _INSTANCE_OVERHEAD_S
        lease = self._lease(compute, solver, len(ids) * per_instance + solver["setup_s"], "solver-" + split)
        logs = run_dir / "solver_logs"
        logs.mkdir(parents=True, exist_ok=True)
        hidden = tuple(self.protocol.get("checker_only") or ())
        views = run_dir / "solver_views"
        runs, artifacts = {}, {}
        try:
            compute.put(lease, str(candidate), "/job/solver")
            self.host.trajectory_journal().append("solver_checker_solve_started", lease_id=str(lease),
                split=split, instances=len(ids), initiator="evaluation_plugin")
            for name in ids:
                # Later inputs are not in the unit yet and earlier outputs have left it, so one
                # instance's run can neither start on the next one nor revise the last one.
                view = solver_view(split_root / name, hidden, views / name)
                try:
                    compute.put(lease, str(view), "/job/instances/" + name)
                finally:
                    if view != split_root / name:
                        shutil.rmtree(view, ignore_errors=True)
                self._exec_with_retry(
                    compute, lease, ["mkdir", "-p", "/job/out/" + name, "/job/logs"],
                    timeout_s=120, instance=name, operation="prepare_output_dir",
                    error_message="solver lease could not create an output directory",
                    cleanup_argv=["rm", "-rf", "/job/out/" + name],
                )
                report, runs[name] = self._launch(compute, lease, name)
                (logs / (name + ".stdout")).write_text(str(report.get("stdout", ""))[-65536:], encoding="utf-8")
                (logs / (name + ".stderr")).write_text(str(report.get("stderr", ""))[-65536:], encoding="utf-8")
                artifacts[name] = compute.get(lease, "/job/out/" + name)
                self._exec_with_retry(
                    compute, lease, ["rm", "-rf", "/job/instances/" + name, "/job/out/" + name],
                    timeout_s=120, instance=name, operation="clear_instance",
                    error_message="solver lease could not clear an instance",
                )
        finally:
            compute.release(lease)
        if sum(artifact.size_bytes for artifact in artifacts.values()) > self.protocol["max_output_bytes"]:
            raise EvaluationExecutionError("solver outputs exceed the configured size", kind="candidate")
        return runs, artifacts

    def _check(self, compute, split_root, outputs, ids, runs, split, run_dir):
        checker, solver = self.protocol["checker"], self.protocol["solver"]
        pending = [name for name in ids if runs[name]["exit_code"] == 0 and not runs[name]["timed_out"]
                   and (outputs[name] / solver["output"]).is_file()]
        results = {name: {"feasible": False, "objective": None,
                          "reason": "timeout" if runs[name]["timed_out"] else
                          "exit_code" if runs[name]["exit_code"] != 0 else "no_output"}
                   for name in ids if name not in pending}
        if not pending:
            return results
        lease = self._lease(compute, checker, len(pending) * checker["timeout_s"] + checker["setup_s"], "checker-" + split)
        try:
            compute.put(lease, str(self.checker_root), "/job/checker")
            for name in pending:
                compute.put(lease, str(split_root / name), "/job/instances/" + name)
                compute.put(lease, str(outputs[name]), "/job/out/" + name)
            for name in pending:
                argv = _substitute(checker["argv"], {"checker": "/job/checker", "instance": "/job/instances/" + name,
                    "output": "/job/out/" + name + "/" + solver["output"], "threads": checker["threads"],
                    "time_limit_s": solver["time_limit_s"]})
                result = compute.exec(lease, argv, timeout_s=checker["timeout_s"])
                (run_dir / "checker_logs").mkdir(parents=True, exist_ok=True)
                (run_dir / "checker_logs" / (name + ".stdout")).write_text(result.stdout[-65536:], encoding="utf-8")
                (run_dir / "checker_logs" / (name + ".stderr")).write_text(result.stderr[-65536:], encoding="utf-8")
                parsed = _last_json(result.stdout) if not result.timed_out else None
                if parsed is None or not isinstance(parsed.get("feasible"), bool):
                    # A solution can crash or stall a checker; it still scores as infeasible.
                    results[name] = {"feasible": False, "objective": None, "reason": "checker_failed"}
                else:
                    # A checker that says why keeps its own word: calling every unhappy
                    # answer "infeasible" hid 68 instances whose model it could not read.
                    said = parsed.get("reason")
                    results[name] = {**parsed, "reason": "checked" if parsed["feasible"]
                                     else (said if isinstance(said, str) and said else "infeasible")}
        finally:
            compute.release(lease)
        return results

    def _shard(self, compute, candidate, split_root, ids, split, run_dir):
        runs, artifacts = self._solve(compute, candidate, split_root, ids, split, run_dir)
        outputs = {name: Path(self.host.artifacts.resolve(artifact)) for name, artifact in artifacts.items()}
        return self._check(compute, split_root, outputs, ids, runs, split, run_dir), runs, artifacts

    def _run(self, candidate, *, split, run_dir):
        run_dir.mkdir(parents=True, exist_ok=True)
        split_root, ids = self._verify_split(split)
        compute = self.host.host_compute()
        count = max(1, min(int(self.protocol.get("shards", 1)), len(ids)))
        shards = [ids[index::count] for index in range(count)]
        try:
            with ThreadPoolExecutor(max_workers=count) as pool:
                done = list(pool.map(lambda part: self._shard(compute, candidate, split_root, part, split, run_dir),
                                     shards))
        except LeaseRejected as error:
            raise EvaluationExecutionError("evaluation compute refused: " + str(error), kind="infrastructure") from error
        results, runs, artifacts = {}, {}, {}
        for shard_results, shard_runs, shard_artifacts in done:
            results.update(shard_results)
            runs.update(shard_runs)
            artifacts.update(shard_artifacts)
        if sum(artifact.size_bytes for artifact in artifacts.values()) > self.protocol["max_output_bytes"]:
            raise EvaluationExecutionError("solver outputs exceed the configured size", kind="candidate")
        output_digest = "sha256:" + hashlib.sha256("\n".join(
            name + " " + artifacts[name].sha256 for name in sorted(artifacts)).encode()).hexdigest()
        self._verify_split(split)
        metric, references = self.protocol["metric"], self.protocol["references"]
        # Only a pool score needs the other attempts, and reading them is a
        # directory listing plus a read per attempt, so it happens only where
        # the score asks for it.
        pool = (_pool_rle_vectors(run_dir, ids, baseline=references, metric=metric)
                if metric["score"] == LEXICOGRAPHIC_POOL else {})
        scores = {name: instance_score(results[name], references[name], metric, pool=pool.get(name, ()))
                  for name in ids}
        del pool
        outcomes = {name: instance_outcome(results[name], metric) for name in ids}
        detail = {name: {**runs[name], **results[name], "reference": references[name], "score": scores[name],
                         "outcome": outcomes[name]}
                  for name in ids}
        (run_dir / "private_instance_results.json").write_text(json.dumps(detail, indent=2) + "\n", encoding="utf-8")
        # The scored metric first, then the ones this protocol also reports --
        # each over its own per-instance scores, each by its own aggregate. The
        # scored one is computed from ``scores`` above rather than again, so the
        # number in the receipt and the numbers in
        # ``private_instance_results.json`` cannot come apart.
        metrics = {metric["id"]: aggregate_scores(scores.values(), metric),
                   FEASIBLE_RATE: sum(r.get("feasible") is True for r in results.values()) / len(ids)}
        for declared in reported_metrics(self.protocol)[1:]:
            also = (scores if declared["score"] == metric["score"]
                    and declared.get("infeasible_score") == metric.get("infeasible_score")
                    else {name: instance_score(results[name], references[name], declared) for name in ids})
            metrics[declared["id"]] = aggregate_scores(also.values(), declared)
        if len(ids) == 1 and metric["score"] != "objective":
            objective = results[ids[0]].get("objective")
            if (isinstance(objective, (int, float)) and not isinstance(objective, bool)
                    and math.isfinite(objective)):
                metrics[MEASURED] = float(objective)
                metrics[RECORD] = reference_objective(references[ids[0]])
        pool_context = (
            pool_feedback_context(
                run_dir, ids, results, references, metric, protocol=self.protocol, _compact=True,
            )
            if metric["score"] == LEXICOGRAPHIC_POOL and self.protocol.get("feedback_detail") != "validity"
            else None
        )
        return {"status": "passed", "split": split, "instances": ids, "output_artifact_sha256": output_digest,
                "metrics": metrics,
                "per_task": instance_rows(self.protocol, results, runs, ids, pool_context=pool_context),
                # Beside the metrics, never in them: which instances were
                # measured and the mean over those alone.
                outcome_classes.METADATA_KEY: outcome_classes.summarize(outcomes, scores, metric=metric["id"])}


def outcome_record(raw, metadata):
    """Copy a runner's outcome record into receipt metadata, checked; a runner without one adds nothing."""
    record = raw.get(outcome_classes.METADATA_KEY)
    if record is None:
        return
    try:
        outcome_classes.read({outcome_classes.METADATA_KEY: record})
    except outcome_classes.OutcomeClassError as error:
        raise SolverCheckerError("solver-checker outcome record is malformed: " + str(error)) from error
    metadata[outcome_classes.METADATA_KEY] = thaw_json(record)


class SolverCheckerAdapter:
    name = NAME

    def __init__(self, runner, protocol, fingerprint):
        self.runner, self.protocol, self.fingerprint = runner, thaw_json(protocol), fingerprint
        self._receipt = None

    def validate_target(self, target):
        if target.get("adapter") != NAME:
            raise SolverCheckerError("target does not select the solver-checker evaluator")
        if target.get("candidate_kind") != self.protocol["candidate_kind"]:
            raise SolverCheckerError("candidate kind differs from the frozen protocol")
        # Every split in the protocol is frozen into Host-private storage, so
        # being in it is the whole requirement. The agent split used to be
        # excluded here as a stand-in for "not frozen"; now that it is frozen
        # the stand-in is simply wrong, and what a score on it measures is the
        # frozen copy -- never the writable one staged into the workspace.
        if target.get("split") not in self.protocol["splits"]:
            raise SolverCheckerError("evaluation requires one frozen Host split")
        names = [m.get("id") if isinstance(m, dict) else None for m in target.get("metrics", ())]
        scored = [self.protocol["metric"]["id"], FEASIBLE_RATE,
                  *(item["id"] for item in reported_metrics(self.protocol)[1:])]
        # A one-instance gap score reports its measurement and record after the scored two.
        reported = scored + list(extra_metrics(self.protocol, target.get("split")))
        if names not in (scored, reported):
            raise SolverCheckerError(
                "solver-checker reports the configured score, then feasible_rate, then every metric "
                "the protocol also reports, in that order: " + ", ".join(scored))
        feedback = target.get("feedback", "aggregate")
        if feedback not in FEEDBACK_MODES:
            raise SolverCheckerError("solver-checker supports " + ", ".join(FEEDBACK_MODES)
                                     + " feedback")
        if feedback == PER_TASK and len(self.protocol["splits"].get(target.get("split")) or ()) < 2:
            # A one-instance split already reports its measurement and record as
            # metrics (``extra_metrics``), so per-task rows would be the same two
            # numbers under a second name -- and a target that declares the mode
            # is saying an algorithm trades off *between* instances.
            raise SolverCheckerError(
                "per-task feedback needs a split with more than one instance; "
                + repr(target.get("split")) + " has one, which already reports "
                + MEASURED + " and " + RECORD)
        if target.get("evaluator_runtime", {}).get("fingerprint") != self.fingerprint:
            raise SolverCheckerError("evaluator fingerprint differs from frozen protocol")

    def prepare(self, target, *, run_dir):
        self.validate_target(target)
        run_dir.mkdir(parents=True, exist_ok=True)
        return run_dir

    def score(self, candidate, target, *, run_dir):
        self.prepare(target, run_dir=run_dir)
        protocol = self.protocol
        try:
            digest = validate_solver_program(candidate, kind=protocol["candidate_kind"],
                entrypoint=protocol["entrypoint"], max_bytes=protocol["max_candidate_bytes"])
        except SolverCheckerError as error:
            raise EvaluationExecutionError(str(error), kind="candidate") from error
        expected = target.get("execution_context", {}).get("candidate_sha256")
        if expected and expected != digest:
            raise SolverCheckerError("solver differs from the frozen candidate")
        try:
            raw = dict(self.runner(Path(candidate), split=target["split"], run_dir=run_dir))
        except BackendError as error:
            raise EvaluationExecutionError(str(error), kind="infrastructure", retryable=True) from error
        names = (protocol["metric"]["id"], FEASIBLE_RATE,
                 *(item["id"] for item in reported_metrics(protocol)[1:]))
        # A one-instance gap score may also report the measurement and its record.
        allowed = {*names, *extra_metrics(protocol, target["split"])}
        metrics = raw.get("metrics")
        if (raw.get("status") != "passed" or raw.get("split") != target["split"]
                or raw.get("instances") != sorted(protocol["splits"][target["split"]])
                or not isinstance(metrics, dict) or not set(names) <= set(metrics) <= allowed
                or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
                       for v in metrics.values())):
            raise SolverCheckerError("solver-checker result is incomplete or mismatches the split")
        if validate_solver_program(candidate, kind=protocol["candidate_kind"], entrypoint=protocol["entrypoint"],
                                   max_bytes=protocol["max_candidate_bytes"]) != digest:
            raise SolverCheckerError("solver changed during evaluation")
        reported = [*names, *(key for key in extra_metrics(protocol, target["split"]) if key in metrics)]
        metadata = {"split": target["split"], "instances": len(raw["instances"]),
                    "output_artifact_sha256": raw["output_artifact_sha256"],
                    "score": protocol["metric"]["score"]}
        if target.get("feedback") == PER_TASK:
            # Only when the target asked. A receipt for an aggregate target is
            # byte-for-byte what it was before this mode existed.
            rows = raw.get("per_task")
            if not isinstance(rows, dict) or sorted(rows) != sorted(raw["instances"]):
                raise SolverCheckerError(
                    "per-task feedback needs one row per instance of the scored split")
            metadata[PER_TASK] = {name: dict(rows[name]) for name in sorted(rows)}
        outcome_record(raw, metadata)
        receipt = EvaluationReceipt(NAME, self.fingerprint, digest,
            {name: float(metrics[name]) for name in reported},
            str(run_dir / "receipt.json"), metadata)
        (run_dir / "receipt.json").write_text(json.dumps(asdict(receipt), indent=2) + "\n", encoding="utf-8")
        self._receipt = receipt
        return receipt

    def receipt(self):
        return self._receipt

    def project_feedback(self, receipt, *, policy):
        mode = policy.get("feedback", "aggregate")
        names = set(policy.get("metrics", ())) if mode in ("aggregate", PER_TASK) else set()
        if self.protocol.get("feedback_detail") == "validity":
            names &= {FEASIBLE_RATE}
        out = {"metrics": {key: value for key, value in receipt.metrics.items() if key in names}}
        if mode == PER_TASK:
            # The Broker validates the rows (``eval_broker.per_task_rows``): it
            # is the Broker that refuses a relative score in a row, so one rule
            # holds for every evaluator rather than per adapter.
            rows = receipt.metadata.get(PER_TASK) if isinstance(receipt.metadata, Mapping) else None
            if rows is not None:
                out[PER_TASK] = {str(name): dict(row) for name, row in rows.items()}
        return out


def solver_checker_capabilities(candidate_kind):
    """What the registered backend accepts: a ``program`` candidate of the configured kind."""
    return EvaluationCapabilities(name=NAME, modalities=frozenset({"program"}),
                                  candidate_kinds=frozenset({candidate_kind}),
                                  feedback_modes=frozenset(FEEDBACK_MODES))


def register_solver_checker_evaluation(registry, *, runner, protocol):
    fingerprint = evaluator_fingerprint(protocol)

    def adapter(target):
        instance = SolverCheckerAdapter(runner, protocol, fingerprint)
        instance.validate_target(target)
        return instance

    def backend(target):
        adapter(target)
        return ThreadedEvaluationBackend(adapter, solver_checker_capabilities(protocol["candidate_kind"]))
    registry.register("evaluation", NAME, adapter)
    registry.register("evaluation_backend", NAME, backend)
    return fingerprint
