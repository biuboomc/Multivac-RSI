"""Solver-program tasks scored by their own checker, as a registered plugin.

One plugin serves every "write a solver, an official checker scores it" task:
the pinned source holds ``instances/<id>/`` directories, a ``checker/``
directory and reference objective values; the run config names the splits
(inline or as a JSON file in the source), the solver and checker command lines
and how objectives become scores. An optional ``sha256sum``-format checksum
file in the source lets a run config pin one file instead of every instance. The
Agent sees the ``dev`` split and the checker; the feedback and final splits
stay Host-private. Every split is frozen into Host-private storage, the
Agent-visible one included, so an unbilled level may be scored on the training
split: what it measures is the frozen copy, not the writable one staged for the
Agent. ``agent_split: null`` declares a run with nothing Agent-visible --
nothing is staged at all -- which is what a run with no Agent (an acceptance
harness for an external algorithm) needs.

A task package may declare what identifies one of its instances, under
``task_spec.json`` ``extra.instance_fingerprints`` (:func:`fingerprint_declaration`):
instance-file fields that hold its id and its target values, with the precision
they are printed at. The plugin then records, while it freezes the splits, those
values for every instance of every split, with which splits the Agent saw, which
scored its feedback and which is final -- the platform's practice-carryover scan
reads that record to say what a final candidate carries of the instances the
Agent practised on (``multivac_rsi.practice_carryover``). The declaration names fields,
never values; which fields identify an instance is the task's to say.
"""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import threading
import re
import shutil

_SOLVER_FIELDS = {"argv", "time_limit_s", "grace_s", "overrun_s", "setup_s", "output", "cpu", "mem_gb", "disk_gb",
                  "threads"}
_CHECKER_FIELDS = {"argv", "timeout_s", "setup_s", "cpu", "mem_gb", "disk_gb", "threads"}
_METRIC_FIELDS = {"id", "objective", "score", "infeasible_score", "scale_floor", "aggregate",
                  # A pool score is read at a stated precision and breaks its ties by a
                  # stated rule. Both are part of what the evaluation measures, so both
                  # belong in the frozen protocol. ``_require`` refuses any key not named
                  # here, so a configuration carrying them does not load until they are.
                  # ``points_cap`` is R: declared, fixed for the run, and read by
                  # ``_pool_points``. Permitted here, required there -- adding a key to
                  # this set makes it loadable, not mandatory.
                  "decimal_places", "tie_break", "points_cap"}
#: The ``task_spec.json`` ``extra`` key under which a task package declares what
#: identifies one of its instances (:func:`fingerprint_declaration`).
FINGERPRINT_DECLARATION = "instance_fingerprints"
_DECLARATION_FIELDS = {"strings", "numbers", "note"}


def _dotted(value, label):
    """``a.b`` or ``a[*].b``: where values that define an instance sit in its JSON."""
    if not isinstance(value, str) or not value or any(not part for part in value.replace("[*]", "").split(".")):
        raise ValueError(label + " must be a dotted path such as target.lab or targets[*].lab")
    return value


def values_at(document, path):
    """Every value at a dotted path; ``[*]`` steps through a list."""
    current = [document]
    for part in path.split("."):
        star = part.endswith("[*]")
        key = part[:-3] if star else part
        nxt = []
        for item in current:
            if isinstance(item, dict) and key in item:
                value = item[key]
                if star:
                    nxt.extend(value if isinstance(value, list) else [])
                else:
                    nxt.append(value)
        current = nxt
    return current


def _instance_file(value, label):
    path = PurePosixPath(value) if isinstance(value, str) else None
    if (not value or path is None or path.is_absolute() or ".." in path.parts or path.as_posix() != value
            or not value.endswith(".json")):
        raise ValueError(label + " must be the relative path of a JSON file inside an instance")
    return value


def _is_number(value):
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def fingerprint_declaration(raw):
    """A task package's ``instance_fingerprints`` declaration, checked.

    ``strings`` lists ``{file, path}``: texts that identify an instance, such
    as its id. ``numbers`` lists ``{file, path, decimals}``: a number or a list
    of numbers that defines an instance, such as its target, printed at
    ``decimals`` places. ``file`` is a JSON file in the instance directory and
    ``path`` a dotted path into it (``targets[*].lab``). ``note`` is what a
    reader of the scan should know about them. The instance directory's own
    name is always recorded as one of its strings.
    """
    if not isinstance(raw, dict) or set(raw) - _DECLARATION_FIELDS:
        raise ValueError("instance_fingerprints is {strings?, numbers?, note?}")
    out = {"strings": [], "numbers": []}
    for key, fields in (("strings", {"file", "path"}), ("numbers", {"file", "path", "decimals"})):
        entries = raw.get(key, [])
        if not isinstance(entries, list):
            raise ValueError("instance_fingerprints.%s is a list" % key)
        for index, entry in enumerate(entries):
            label = "instance_fingerprints.%s[%d]" % (key, index)
            if not isinstance(entry, dict) or set(entry) != fields:
                raise ValueError(label + " is {" + ", ".join(sorted(fields)) + "}")
            checked = {"file": _instance_file(entry["file"], label + ".file"),
                       "path": _dotted(entry["path"], label + ".path")}
            if key == "numbers":
                decimals = entry["decimals"]
                if isinstance(decimals, bool) or not isinstance(decimals, int) or not 0 <= decimals <= 12:
                    raise ValueError(label + ".decimals is the printed precision, 0 to 12")
                checked["decimals"] = decimals
            out[key].append(checked)
    if not out["strings"] and not out["numbers"]:
        raise ValueError("instance_fingerprints declares no strings and no numbers")
    note = raw.get("note", "")
    if not isinstance(note, str):
        raise ValueError("instance_fingerprints.note is text")
    if note:
        out["note"] = note
    return out


def instance_fingerprints(folder, declaration, name):
    """``(strings, numbers, found)`` of one instance directory under a checked declaration.

    ``found`` holds ``(kind, index)`` of each declared entry this instance had
    a value for, so that a declaration no instance satisfies -- a mistyped
    path -- is refused rather than recording nothing.
    """
    folder = Path(folder)
    strings = [{"field": "instance directory name", "value": name}] if 4 <= len(name) <= 256 else []
    seen = {name.lower()} if strings else set()
    numbers, found, documents = [], set(), {}

    def document(rel):
        if rel not in documents:
            path = folder / rel
            documents[rel] = (json.loads(path.read_text(encoding="utf-8"))
                              if path.is_file() and not path.is_symlink() else None)
        return documents[rel]

    for index, entry in enumerate(declaration["strings"]):
        body = document(entry["file"])
        for value in values_at(body, entry["path"]) if body is not None else ():
            if isinstance(value, str) and 4 <= len(value) <= 256:
                found.add(("strings", index))
                if value.lower() not in seen:
                    seen.add(value.lower())
                    strings.append({"field": entry["file"] + ":" + entry["path"], "value": value})
    for index, entry in enumerate(declaration["numbers"]):
        body = document(entry["file"])
        for value in values_at(body, entry["path"]) if body is not None else ():
            if _is_number(value):
                row = [value]
            elif isinstance(value, list) and 1 <= len(value) <= 64 and all(_is_number(v) for v in value):
                row = list(value)
            else:
                continue
            found.add(("numbers", index))
            numbers.append({"field": entry["file"] + ":" + entry["path"], "values": row,
                            "decimals": entry["decimals"]})
    return strings, numbers, found


def _file_sha256(path):
    # Instance files reach several GB; hash them in chunks rather than in memory.
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


#: Compiled Python is a by-product of reading a prepared source, never part of its
#: content. A checker is Python, and anything that imports it -- a local reference
#: run, a lease that mounts the source, an operator reading it -- drops
#: ``__pycache__`` beside it. The platform only ever reads a prepared source, so it
#: cannot be the thing that keeps that directory clean, and it must not treat the
#: directory as data: a stray ``.pyc`` under ``checker/`` refused the whole launch
#: ("source file differs from its checksum"), because ``_verify_checksums`` walked
#: every file and nothing had pinned the bytecode. It also moved the frozen checker
#: digest, and ``stage`` copied it into the Agent's own view. So every place that
#: digests, pins or copies a prepared source leaves compiled Python out, and the
#: one rule lives here.
_BYTECODE_SUFFIXES = (".pyc", ".pyo")

#: What a copy of a prepared source tree leaves behind; the same rule as ``is_bytecode``.
IGNORE_BYTECODE = shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo")


def is_bytecode(relative):
    """Whether a path inside a prepared source is compiled Python rather than content."""
    relative = PurePosixPath(Path(relative).as_posix())
    return "__pycache__" in relative.parts or relative.suffix in _BYTECODE_SUFFIXES


def source_files(folder):
    """Every entry under a prepared source folder, compiled Python aside."""
    folder = Path(folder)
    return [item for item in sorted(folder.rglob("*")) if not is_bytecode(item.relative_to(folder))]


def source_identity(path):
    """``path_identity`` of a prepared source tree, ignoring compiled Python.

    A copy made with ``IGNORE_BYTECODE`` has none, so its plain ``path_identity``
    equals this digest -- which is what lets ``freeze`` verify the frozen copy
    against a digest taken from a source that may have collected bytecode since.
    """
    from multivac_rsi.artifacts import path_identity
    return path_identity(path, skip=is_bytecode)


def _require(raw, allowed, required, label):
    if not isinstance(raw, dict):
        raise ValueError(label + " must be an object")
    unknown, missing = set(raw) - set(allowed), set(required) - set(raw)
    if unknown or missing:
        raise ValueError(label + " fields differ: unknown " + ", ".join(sorted(unknown))
                         + "; missing " + ", ".join(sorted(missing)))
    return dict(raw)


def _positive(raw, names, label):
    for name in names:
        value = raw[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
            raise ValueError(label + "." + name + " must be positive")


def _splits(raw, names):
    from multivac_rsi_evals_solvers.solver_checker_backend import _ID
    # ``agent`` is None for a run with nothing Agent-visible, and a name that
    # is not declared is not required to exist.
    required = {value for value in names.values() if value}
    if not isinstance(raw, dict) or required - set(raw):
        raise ValueError("splits must name the declared agent, feedback and final splits")
    seen, splits = set(), {}
    for name, ids in raw.items():
        if not isinstance(ids, list) or not ids or any(not isinstance(i, str) or not _ID.fullmatch(i) for i in ids):
            raise ValueError("split " + str(name) + " must list safe instance identifiers")
        if seen & set(ids) or len(set(ids)) != len(ids):
            raise ValueError("instances must belong to exactly one split")
        seen |= set(ids)
        splits[name] = sorted(ids)
    return splits


def _argv(raw, label):
    from multivac_rsi_evals_solvers.solver_checker_backend import _PLACEHOLDERS
    if not isinstance(raw, list) or not raw or any(not isinstance(token, str) or not token for token in raw):
        raise ValueError(label + " must be a nonempty list of strings")
    for token in raw:
        rest = token
        for placeholder in _PLACEHOLDERS:
            rest = rest.replace(placeholder, "")
        if "{" in rest or "}" in rest:
            raise ValueError(label + " uses an unknown placeholder: " + token)
    return list(raw)


# Bounded scalar-only result cache for chart_pool_scores (retains zero RLE vectors / raw refs).
_CHART_POOL_RESULT_CACHE_LIMIT = 256
_CHART_POOL_RESULT_LOCK = threading.Lock()
_CHART_POOL_RESULT_CACHE: OrderedDict[tuple, dict[str, Any]] = OrderedDict()
_CHART_POOL_INFLIGHT: dict[tuple, dict[str, Any]] = {}


def _clear_chart_pool_result_cache() -> None:
    with _CHART_POOL_RESULT_LOCK:
        _CHART_POOL_RESULT_CACHE.clear()


class SolverCheckerEvaluation:
    """Fixed checker evaluation of an editable solver directory in offline leases."""

    @classmethod
    def evaluation_shape(cls):
        return ('solver_checker', ('llm',), ('solver_program',))

    @classmethod
    def catalog_entry(cls):
        from multivac_rsi.library_catalog import LibraryEntry
        return LibraryEntry(
            'eval', 'solver_checker', 'multivac_rsi', 'run a submitted solver program and check its certificate',
            status='implemented', entrypoint='registered:multivac_rsi.task_evaluations:solver-checker',
            notes='fifteen packages share it: the ten Few Shots probes and the five challenge tasks',
        )


    def __init__(self, *, evaluator_compute, image, source, splits, solver, checker, metric, reference_id,
                 instances_dir="instances", checker_dir="checker", references="references.json",
                 feedback_split="validation", final_split="test", agent_split="dev", suite="solver task",
                 candidate_kind="solver_program", entrypoint="run.sh", require_offline=True, checksums=None,
                 shards=1, max_candidate_mb=64, max_output_mb=512, ready_timeout_s=3600, max_evaluator_leases=400,
                 checker_only=(), feedback_detail="measure", also=()):
        from multivac_rsi_evals_solvers.solver_checker_backend import AGGREGATES, FEEDBACK_DETAILS, SCORES, _ID
        self.compute_config, self.image, self.source = evaluator_compute, image, source
        self.reference_id, self.suite = reference_id, suite
        self.paths = {"instances": instances_dir, "checker": checker_dir, "references": references}
        if isinstance(splits, str):
            self.paths["splits"] = splits
        if checksums is not None:
            self.paths["checksums"] = checksums
        for label, rel in self.paths.items():
            path = PurePosixPath(rel) if isinstance(rel, str) else None
            if not rel or path is None or path.is_absolute() or ".." in path.parts:
                raise ValueError(label + " must be a relative path inside the source")
        # ``agent_split: null`` is a run with no Agent-visible split: nothing
        # is staged for an improvement side to read. Every split is frozen and
        # therefore Host-evaluable either way (see ``freeze``), so this setting
        # now decides only what is staged, not what can be scored.
        self.split_names = {"agent": agent_split or None, "feedback": feedback_split,
                            "final": final_split}
        # A split file in the source is read once the source is verified.
        self.splits = None if isinstance(splits, str) else _splits(splits, self.split_names)
        if isinstance(shards, bool) or not isinstance(shards, int) or not 1 <= shards <= 64:
            raise ValueError("shards must be an integer from 1 to 64")
        self.shards = shards
        self.solver = _require(solver, _SOLVER_FIELDS, {"argv", "time_limit_s", "output"}, "solver")
        self.solver = {"grace_s": 30, "setup_s": 600, "cpu": 2, "mem_gb": 8, "disk_gb": 20, "threads": 1, **self.solver}
        self.solver.setdefault("overrun_s", min(2, self.solver["grace_s"]))
        self.solver["argv"] = _argv(self.solver["argv"], "solver.argv")
        _positive(self.solver, ("time_limit_s", "grace_s", "overrun_s", "setup_s", "cpu", "mem_gb", "disk_gb", "threads"),
                  "solver")
        # A run longer than time_limit_s + overrun_s is a timeout; grace_s only bounds the wait for it.
        if self.solver["overrun_s"] > self.solver["grace_s"]:
            raise ValueError("solver.overrun_s must not exceed solver.grace_s")
        if not isinstance(self.solver["output"], str) or "/" in self.solver["output"] or not self.solver["output"]:
            raise ValueError("solver.output must be a plain file name")
        self.checker = _require(checker, _CHECKER_FIELDS, {"argv", "timeout_s"}, "checker")
        self.checker = {"setup_s": 600, "cpu": 2, "mem_gb": 8, "disk_gb": 20, "threads": 1, **self.checker}
        self.checker["argv"] = _argv(self.checker["argv"], "checker.argv")
        _positive(self.checker, ("timeout_s", "setup_s", "cpu", "mem_gb", "disk_gb", "threads"), "checker")
        self.metric = _require(metric, _METRIC_FIELDS, {"id", "objective", "score", "infeasible_score"}, "metric")
        if self.metric["objective"] not in {"minimize", "maximize"} or self.metric["score"] not in SCORES:
            raise ValueError("metric.objective is minimize/maximize and metric.score is one of " + ", ".join(SCORES))
        if self.metric["score"] == "ratio" and self.metric["objective"] != "minimize":
            raise ValueError("ratio scores need a minimized objective; use relative_gap otherwise")
        if not _ID.fullmatch(str(self.metric["id"])) or self.metric["id"] == "feasible_rate":
            raise ValueError("metric.id must be a safe name other than feasible_rate")
        if self.metric.get("aggregate", "mean") not in AGGREGATES:
            raise ValueError("metric.aggregate is one of " + ", ".join(AGGREGATES))
        # Metrics this target also reports and never optimises. Each is the
        # scored metric with its own fields over it, so one says only what
        # differs -- its ``score`` mode, its ``aggregate`` -- and inherits the
        # objective, the penalty and the scale floor. The point of having them
        # is a worst-case score: with ``aggregate: max`` the scored number says
        # nothing about the instances that are not the worst, and an algorithm
        # (or a person deciding when to stop a run) needs the level beside the
        # worst case to tell "everything improved" from "one case moved".
        self.also = tuple(dict(item) for item in (also or ()))
        seen = {self.metric["id"], "feasible_rate"}
        for item in self.also:
            entry = _require(item, _METRIC_FIELDS, {"id", "score"}, "also")
            if not _ID.fullmatch(str(entry["id"])) or entry["id"] in seen:
                raise ValueError("every also[].id must be a safe name, distinct from the scored "
                                 "metric, from feasible_rate and from each other")
            seen.add(entry["id"])
            if entry["score"] not in SCORES:
                raise ValueError("also[].score is one of " + ", ".join(SCORES))
            if entry.get("aggregate", "mean") not in AGGREGATES:
                raise ValueError("also[].aggregate is one of " + ", ".join(AGGREGATES))
            if entry.get("objective", self.metric["objective"]) not in {"minimize", "maximize"}:
                raise ValueError("also[].objective is minimize or maximize")
        self.candidate_kind, self.entrypoint = candidate_kind, entrypoint
        self.require_offline = require_offline
        self.limits = {"max_candidate_bytes": int(max_candidate_mb) << 20, "max_output_bytes": int(max_output_mb) << 20,
                       "ready_timeout_s": int(ready_timeout_s), "max_evaluator_leases": int(max_evaluator_leases)}
        # Instance files only the checker may read (a reference answer, a sealed key):
        # never staged to a solver lease or to the Agent. Instance-relative globs.
        if isinstance(checker_only, str) or not isinstance(checker_only, (list, tuple)):
            raise ValueError("checker_only lists instance-relative globs")
        for pattern in checker_only:
            path = PurePosixPath(pattern) if isinstance(pattern, str) else None
            if not pattern or path is None or path.is_absolute() or ".." in path.parts:
                raise ValueError("checker_only entries are instance-relative globs: " + repr(pattern))
        self.checker_only = list(checker_only)
        # What the Agent's feedback discloses per instance (solver_checker_backend).
        if feedback_detail not in FEEDBACK_DETAILS:
            raise ValueError("feedback_detail is one of " + ", ".join(FEEDBACK_DETAILS))
        self.feedback_detail = feedback_detail
        self.resolver = self.eval_host = None
        # The task package's, read at prepare (``extra.instance_fingerprints``).
        self.fingerprint_declaration = None

    def configure_compute(self, resolver):
        self.resolver = resolver

    def _source_path(self, context, key):
        root = Path(context.sources[self.source]).resolve()
        path = (root / self.paths[key]).resolve()
        if not path.is_relative_to(root):
            raise ValueError("configured path escapes its source: " + key)
        return path

    def _verify_checksums(self, context, instances, checker):
        root = Path(context.sources[self.source]).resolve()
        listed = {}
        for line in self._source_path(context, "checksums").read_text(encoding="utf-8").splitlines():
            digest, _, rel = line.strip().partition("  ")
            if line.strip():
                listed[rel.lstrip("*")] = digest
        files = [self._source_path(context, key) for key in ("references", "splits") if key in self.paths]
        for folder in (instances, checker):
            files += source_files(folder)
        for item in files:
            rel = item.relative_to(root).as_posix()
            if item.is_symlink():
                raise ValueError("source data must not contain links: " + rel)
            if item.is_file() and listed.get(rel) != _file_sha256(item):
                raise ValueError("source file differs from its checksum: " + rel)

    def _agent_ids(self):
        """The Agent-visible instances; empty when no agent split is declared."""
        name = self.split_names["agent"]
        return list(self.splits[name]) if name else []

    def _visible_splits(self):
        """The splits the Agent sees."""
        return [self.split_names["agent"]] if self.split_names["agent"] else []

    #: Whether this evaluation writes the held-out fingerprint record itself.
    #: :class:`PlanHarnessEvaluation` does, after this class has frozen the
    #: splits, with every held-out instance's files and the numbers its prompt
    #: files carry; that record replaces whatever is at the same path, so this
    #: class does not write a narrower one underneath it.
    records_held_out_fingerprints = False

    def _record_instance_fingerprints(self, context):
        """Record what identifies every frozen instance, as the task package declares it.

        For the platform's practice-carryover scan of the final candidates
        (``multivac_rsi.practice_carryover``): every split, with which the Agent
        saw, which scored its feedback and which is final. Read from the frozen
        copies, checker-only files included: a target the Agent never read can
        still be hard-coded from what its feedback taught it.
        """
        declaration = self.fingerprint_declaration
        if declaration is None or getattr(context, "host", None) is None:
            return None
        from multivac_rsi.practice_carryover import record_instance_fingerprints
        instances, found = [], set()
        for split, ids in self.splits.items():
            for name in ids:
                strings, numbers, hits = instance_fingerprints(self.private / "splits" / split / name,
                                                               declaration, name)
                found |= hits
                if strings or numbers:
                    instances.append({"id": name, "split": split, "strings": strings, "numbers": numbers})
        missing = ["%s[%d] %s:%s" % (key, index, entry["file"], entry["path"])
                   for key in ("strings", "numbers") for index, entry in enumerate(declaration[key])
                   if (key, index) not in found]
        if missing:
            raise ValueError("instance_fingerprints declares fields no instance has a value for: "
                             + ", ".join(missing))
        visible = set(self._visible_splits())
        if not self.records_held_out_fingerprints:
            self._record_held_out_fingerprints(context, instances, visible)
        roles = {split: {"agent_visible": split in visible, "feedback": split == self.split_names["feedback"],
                         "final": split == self.split_names["final"]} for split in self.splits}
        task = getattr(getattr(context, "package", None), "task_spec", None)
        return record_instance_fingerprints(
            context.host.run_dir, instances, splits=roles, source=self.source, note=declaration.get("note", ""),
            declared_by="task package %s: task_spec.json extra.%s" % (getattr(task, "task_id", "?"),
                                                                      FINGERPRINT_DECLARATION))

    def _record_held_out_fingerprints(self, context, instances, visible):
        """Register the instances no Agent sees with the run's training guard.

        The same frozen instances as the practice-carryover record above, in the
        record ``multivac_rsi.heldout_guard`` loads: a weights run checks every
        training snapshot it submits against it. An evaluation that writes no
        record leaves training unchecked -- which the run reports as "not
        performed", not as clean -- so a task that can name its instances
        writes one.

        What is registered, per held-out instance: the declared strings, the
        declared number tuples, and the digest of every file of the frozen
        instance directory (checker-only files included). Two honest limits.
        A tuple of fewer than two numbers is dropped: any transcript holds
        single numbers, so one value is not a fingerprint -- a task whose
        held-out answer is a single number (pKa's reference) is covered by the
        practice-carryover scan of the final candidates instead, not here. And
        the record carries one tolerance for every number, the guard's default,
        rather than the per-entry ``decimals`` the declaration gives.
        """
        from multivac_rsi.heldout_guard import file_fingerprint, record_fingerprints
        held = []
        for row in instances:
            if row["split"] in visible:
                continue
            folder = self.private / "splits" / row["split"] / row["id"]
            held.append({
                "id": row["id"], "split": row["split"],
                # The declaration's own shape is {field, value} and {field, values,
                # decimals}; the guard compares the values alone.
                "strings": [item["value"] for item in row["strings"] if len(item["value"]) >= 4],
                "numbers": [list(item["values"]) for item in row["numbers"] if len(item["values"]) >= 2],
                "files": [file_fingerprint(item) for item in sorted(folder.rglob("*"))
                          if item.is_file() and not item.is_symlink()],
            })
        if held:
            record_fingerprints(context.host.run_dir, held, source=self.source)

    def evaluation_capabilities(self):
        """The registered backend's capabilities, checked before any lease (``multivac_rsi.evaluation_preflight``)."""
        from multivac_rsi_evals_solvers.solver_checker_backend import solver_checker_capabilities
        return solver_checker_capabilities(self.candidate_kind)

    def designate_final_attempt(self, pool):
        """The attempt the Host designates, recomputed over the final pool.

        Read by ``ConfiguredTaskSetup._final_candidate``. Declared only for a
        pool score: every other mode's number is a property of the attempt
        alone, so the best recorded one is already the right answer and
        returning None leaves the platform's own behaviour in place.

        This is the Host's designation. The Agent's own selection goes through
        the broker and is not consulted here.
        """
        from multivac_rsi_evals_solvers.solver_checker_backend import (LEXICOGRAPHIC_POOL,
                                                                      designate_by_pool_rank)
        if self.metric["score"] != LEXICOGRAPHIC_POOL:
            return None
        return designate_by_pool_rank(pool, self.metric)

    def ranks_against_pool(self) -> bool:
        """Whether this evaluation's primary score is a property of the pool.

        Read by the configured task setup: such a score's recorded numbers are
        not comparable across attempts, so the broker orders attempts by
        :meth:`designate_final_attempt` instead, a numeric score stop is
        refused, and the final protocol's arms are rescored symmetrically.
        """
        from multivac_rsi_evals_solvers.solver_checker_backend import LEXICOGRAPHIC_POOL
        return self.metric["score"] == LEXICOGRAPHIC_POOL

    def rank_pool(self, pool, *, baseline_contends=False):
        """The current designation over ``pool`` (the broker's scored attempts)."""
        from multivac_rsi_evals_solvers.solver_checker_backend import designate_by_pool_rank
        return designate_by_pool_rank(pool, self.metric, baseline_contends=baseline_contends)

    @classmethod
    def chart_pool_scores(
        cls,
        base_run_dir: Path,
        attempt_ids: Sequence[str],
        *,
        evaluation_options: Mapping[str, Any] | None = None,
        state: Mapping[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        """Re-score completed attempts against one shared pool for chart display, or None for non-pool metrics."""
        from multivac_rsi_evals_solvers.solver_checker_backend import (
            _ID,
            BASELINE,
            LEXICOGRAPHIC_POOL,
            SolverCheckerError,
            _reclaim_memory,
            rescore_pool_fast,
        )

        base = Path(base_run_dir)
        metric = evaluation_options.get("metric") if isinstance(evaluation_options, Mapping) else None
        if not isinstance(metric, Mapping):
            proto_path = base / "heval/solver_checker_protocol.json"
            if proto_path.is_file() and not proto_path.is_symlink():
                try:
                    proto = json.loads(proto_path.read_text(encoding="utf-8"))
                    if isinstance(proto, Mapping) and isinstance(proto.get("metric"), Mapping):
                        metric = proto["metric"]
                except (OSError, ValueError):
                    metric = None
        if not isinstance(metric, Mapping):
            cfg_path = base / "control/run_config.json"
            if cfg_path.is_file() and not cfg_path.is_symlink():
                try:
                    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
                    ts_eval = ((cfg.get("task_setup") or {}).get("options") or {}).get("evaluation") or {}
                    ev = ts_eval if isinstance(ts_eval, Mapping) and ts_eval else (cfg.get("evaluation") or {})
                    opts = ev.get("options") if isinstance(ev, Mapping) else None
                    if isinstance(opts, Mapping) and isinstance(opts.get("metric"), Mapping):
                        metric = opts["metric"]
                except (OSError, ValueError):
                    metric = None
        if not isinstance(metric, Mapping) or metric.get("score") != LEXICOGRAPHIC_POOL:
            return None
        cap = metric.get("points_cap")
        dec = metric.get("decimal_places")
        if (isinstance(cap, bool) or not isinstance(cap, int) or cap < 1
                or isinstance(dec, bool) or not isinstance(dec, int) or dec < 0):
            return None

        heval_root = base / "heval"
        if not heval_root.is_dir() or heval_root.is_symlink():
            return None
        heval_real = heval_root.resolve()

        def _contained_eval_dir(candidate: Path) -> Path | None:
            try:
                cand_real = candidate.resolve()
            except OSError:
                return None
            if cand_real == heval_real or not cand_real.is_relative_to(heval_real):
                return None
            probe = candidate
            while True:
                if probe.is_symlink():
                    return None
                if probe == heval_root or probe == heval_real:
                    break
                parent = probe.parent
                if parent == probe:
                    break
                probe = parent
            cur = heval_root
            for part in cand_real.relative_to(heval_real).parts:
                cur = cur / part
                if cur.is_symlink():
                    return None
            results_file = cur / "private_instance_results.json"
            if not cur.is_dir() or results_file.is_symlink() or not results_file.is_file():
                return None
            return cur

        eval_root = heval_root / "evaluation_runs"
        cand_evals = state.get("candidate_evaluations") if isinstance(state, Mapping) else None
        pool_entries: list[dict[str, str]] = []
        seen_aids: set[str] = set()
        for raw_aid in attempt_ids:
            if not isinstance(raw_aid, str) or not raw_aid or raw_aid == BASELINE or raw_aid in seen_aids:
                continue
            if not _ID.fullmatch(raw_aid):
                continue
            eval_dir = _contained_eval_dir(eval_root / raw_aid) if (eval_root.is_dir() and not eval_root.is_symlink()) else None
            if eval_dir is None and isinstance(cand_evals, Mapping):
                handle = (cand_evals.get(raw_aid) or {}).get("handle")
                recorded_dir = handle.get("run_dir") if isinstance(handle, Mapping) else None
                if isinstance(recorded_dir, str) and recorded_dir:
                    eval_dir = _contained_eval_dir(Path(recorded_dir))
            if eval_dir is not None:
                seen_aids.add(raw_aid)
                pool_entries.append({"attempt_id": raw_aid, "evaluation_run_dir": str(eval_dir)})

        if not pool_entries:
            return None

        pool_sig: list[tuple[str, str, int, int, int]] = []
        for entry in pool_entries:
            rpath = Path(entry["evaluation_run_dir"]) / "private_instance_results.json"
            try:
                st = rpath.stat()
            except OSError:
                return None
            pool_sig.append((entry["attempt_id"], str(rpath), st.st_ino, st.st_mtime_ns, st.st_size))
        try:
            metric_key = json.dumps(dict(metric), sort_keys=True, separators=(",", ":"))
        except (TypeError, ValueError):
            metric_key = repr(sorted((str(k), repr(v)) for k, v in metric.items()))
        cache_key = (str(heval_real), metric_key, id(rescore_pool_fast), tuple(pool_sig))

        def _copy_chart_result(payload: Mapping[str, Any] | None) -> dict[str, Any] | None:
            if payload is None:
                return None
            return {
                "points": dict(payload["points"]),
                "baseline": payload["baseline"],
                "designated_attempt": payload["designated_attempt"],
                "ranks": dict(payload["ranks"]),
                "pool_size": int(payload["pool_size"]),
            }

        with _CHART_POOL_RESULT_LOCK:
            hit = _CHART_POOL_RESULT_CACHE.get(cache_key)
            if hit is not None:
                _CHART_POOL_RESULT_CACHE.move_to_end(cache_key)
                return _copy_chart_result(hit)
            inflight = _CHART_POOL_INFLIGHT.get(cache_key)
            if inflight is None:
                inflight = {"event": threading.Event(), "result": None, "done": False}
                _CHART_POOL_INFLIGHT[cache_key] = inflight
                leader = True
            else:
                leader = False

        if not leader:
            inflight["event"].wait()
            return _copy_chart_result(inflight["result"])

        computed: dict[str, Any] | None = None
        try:
            try:
                res = rescore_pool_fast(
                    pool_entries,
                    metric,
                    baseline_contends=True,
                    include_head_to_head=False,
                    use_cache=False,
                )
            except SolverCheckerError:
                res = None
            finally:
                _reclaim_memory()
            if isinstance(res, Mapping):
                pool_share = res.get("pool_share_by_attempt") or {}
                ranks = res.get("rank_by_attempt") or {}
                scored_aids = [entry["attempt_id"] for entry in pool_entries]
                points = {aid: float(pool_share[aid]) for aid in scored_aids if aid in pool_share}
                if points:
                    cand_raw_ranks = [int(ranks[aid]) for aid in scored_aids if aid in ranks]
                    rank_lookup = {
                        raw_r: 1 + sum(1 for other in cand_raw_ranks if other < raw_r)
                        for raw_r in set(cand_raw_ranks)
                    }
                    candidate_ranks = {aid: rank_lookup[int(ranks[aid])] for aid in scored_aids if aid in ranks}
                    computed = {
                        "points": points,
                        "baseline": float(pool_share[BASELINE]) if BASELINE in pool_share else None,
                        "designated_attempt": res.get("attempt_id"),
                        "ranks": candidate_ranks,
                        "pool_size": len(pool_entries),
                    }
            if computed is not None:
                with _CHART_POOL_RESULT_LOCK:
                    _CHART_POOL_RESULT_CACHE[cache_key] = computed
                    _CHART_POOL_RESULT_CACHE.move_to_end(cache_key)
                    while len(_CHART_POOL_RESULT_CACHE) > _CHART_POOL_RESULT_CACHE_LIMIT:
                        _CHART_POOL_RESULT_CACHE.popitem(last=False)
            inflight["result"] = computed
            inflight["done"] = True
            return _copy_chart_result(computed)
        finally:
            with _CHART_POOL_RESULT_LOCK:
                if _CHART_POOL_INFLIGHT.get(cache_key) is inflight:
                    del _CHART_POOL_INFLIGHT[cache_key]
            inflight["event"].set()

    def final_arm_scores(self, arms):
        """The final protocol's arms, each scored against the others (order-free)."""
        from multivac_rsi_evals_solvers.solver_checker_backend import rescore_arms_symmetrically
        return rescore_arms_symmetrically(arms, self.metric)

    def primary_ceiling(self, n_instances):
        """The most a split of ``n_instances`` can score, when that is known."""
        from multivac_rsi_evals_solvers.solver_checker_backend import primary_ceiling
        return primary_ceiling(self.metric, n_instances)

    def reference_at_ceiling(self, metrics, evaluation_run_dir):
        """A sentence when a reference's primary already equals the metric's ceiling, else None.

        A reference at the ceiling leaves no candidate any room to score above
        it: the run cannot show a gain on its primary metric at all. The pool
        score's at-submit form scores the reference 0; this is the guard that
        says so on a real run, for this metric and any later one.
        """
        detail = Path(evaluation_run_dir) / "private_instance_results.json"
        try:
            count = len(json.loads(detail.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            return None
        ceiling = self.primary_ceiling(count)
        value = (metrics or {}).get(self.metric["id"])
        if ceiling is None or not isinstance(value, (int, float)) or isinstance(value, bool):
            return None
        if value >= ceiling:
            return ("its %s is %g, the most %d instances can score under this metric: no candidate can"
                    " score above the reference, so the run cannot show a gain on its primary metric"
                    % (self.metric["id"], value, count))
        return None

    def metric_directions(self):
        """Which way each scored metric points, from the configuration alone.

        :meth:`prepare` writes these into the target, and the launch check
        (``ConfiguredTaskSetup.evaluation_capability_check``) compares them with
        the task package's declared goals before anything is leased -- which it
        can only do because they need no context.
        """
        from multivac_rsi_evals_solvers.solver_checker_backend import score_direction
        out = {self.metric["id"]: score_direction(self.metric), "feasible_rate": "maximize"}
        for item in self.also:
            out[item["id"]] = score_direction({"score": item["score"],
                                               "objective": item.get("objective", self.metric["objective"])})
        return out

    def evaluation_fields(self):
        """The capability fields :meth:`prepare` sets on the target."""
        from multivac_rsi_evals_solvers.solver_checker_backend import NAME
        return {"adapter": NAME, "candidate_kind": self.candidate_kind,
                "backend_api_version": "multivac_rsi.evaluation_backend.v1", "execution_mode": "async",
                "required_capabilities": ["asynchronous"]}

    def prepare(self, context):
        from multivac_rsi.agent_cpu import assert_image_digest_pinned
        from multivac_rsi.artifacts import path_identity
        from multivac_rsi.compute.backend import NetworkMode
        from multivac_rsi.compute.resolver import ComputeBackendResolver
        from multivac_rsi_evals_solvers.solver_checker_backend import (FEASIBLE_RATE, NAME, extra_metrics,
                                                            evaluator_fingerprint)
        from multivac_rsi.config_snapshot import thaw_json
        extra = getattr(getattr(getattr(context, "package", None), "task_spec", None), "extra", None)
        declared = extra.get(FINGERPRINT_DECLARATION) if extra is not None else None
        self.fingerprint_declaration = None if declared is None else fingerprint_declaration(thaw_json(declared))
        self.image = assert_image_digest_pinned(self.image)
        if not re.fullmatch(r"(?:[^@\s]+@sha256:[0-9a-f]{64}|sha256:[0-9a-f]{64})", self.image):
            raise ValueError("solver-checker image must name a built image digest (@sha256:<64 hex> or local sha256:<64 hex>)")
        if self.source not in context.sources:
            raise ValueError("solver-checker source is not a configured source: " + self.source)
        instances, checker = self._source_path(context, "instances"), self._source_path(context, "checker")
        if "splits" in self.paths:
            self.splits = _splits(json.loads(self._source_path(context, "splits").read_text(encoding="utf-8")),
                                  self.split_names)
        if "checksums" in self.paths:
            self._verify_checksums(context, instances, checker)
        references = json.loads(self._source_path(context, "references").read_text(encoding="utf-8"))
        hidden = [i for name, ids in self.splits.items() if name != self.split_names["agent"] for i in ids]
        if not isinstance(references, dict) or any(name not in references for name in hidden):
            raise ValueError("reference values must cover every Host split instance")
        from multivac_rsi_evals_solvers.solver_checker_backend import (
            SolverCheckerError, reference_objective)
        for name in self._agent_ids() + hidden:
            if name not in references:
                continue
            try:
                reference_objective(references[name])
            except SolverCheckerError as error:
                raise ValueError("reference value is unusable: " + name + ": " + str(error)) from error
        digests = {split: {name: source_identity(instances / name)["sha256"] for name in ids}
                   for split, ids in self.splits.items()}
        if not checker.is_dir():
            raise ValueError("checker must be a directory in the source")
        self.backend = (self.resolver or ComputeBackendResolver()).create(self.compute_config)
        capabilities = self.backend.capabilities()
        if self.require_offline and (not capabilities.protected_runtime or NetworkMode.NONE not in capabilities.network_modes):
            raise ValueError("solver-checker requires protected offline execution")
        self.data = {"instances": instances, "checker": checker}
        self.protocol = {"image": self.image, "candidate_kind": self.candidate_kind, "entrypoint": self.entrypoint,
            "solver": dict(self.solver), "checker": dict(self.checker), "metric": dict(self.metric),
            "splits": digests, "agent_split": self.split_names["agent"],
            "references": {name: references[name] for name in sorted(references) if name in set(hidden) |
                           set(self._agent_ids())},
            "checker_sha256": source_identity(checker)["sha256"],
            "source_pin": {k: v for k, v in context.source_pins.get(self.source, {}).items() if k != "path"},
            "shards": self.shards,
            # Only when declared, so a protocol that declares none keeps its fingerprint.
            **({"also": [dict(item) for item in self.also]} if self.also else {}),
            **({"checker_only": list(self.checker_only)} if self.checker_only else {}),
            **({"feedback_detail": self.feedback_detail} if self.feedback_detail != "measure" else {}),
            **{k: v for k, v in self.limits.items() if k != "max_evaluator_leases"}}
        self.fingerprint = evaluator_fingerprint(self.protocol)
        # Each score points the way its mode makes it point (``score_direction``):
        # gap, ratio and primal-gap scores lower-is-better, an objective score
        # the problem's own way, a pool score higher-is-better.
        disclosed = self.feedback_detail == "measure"
        directions = self.metric_directions()
        metric = {"id": self.metric["id"], "direction": directions[self.metric["id"]], "public": disclosed}
        return {**self.evaluation_fields(), "suite": self.suite, "split": self.split_names["feedback"],
                "metrics": [metric, {"id": FEASIBLE_RATE, "direction": "maximize", "public": True},
                            # The scored metric is first, and the broker reads the
                            # first public goal as the primary one: the stop
                            # threshold, ``improved`` and the selection are all
                            # that one. These are reported beside it.
                            *({"id": item["id"], "direction": directions[item["id"]], "public": disclosed}
                              for item in self.also),
                            # Reported, never optimised: the Agent reads its own number and the record.
                            # An objective score is already that number and names no record.
                            *({"id": name, "direction": self.metric["objective"], "public": disclosed}
                              for name in extra_metrics(self.protocol, self.split_names["feedback"]))],
                "baseline": {"required": True, "comparison": "matched_reference_solver", "metric": self.metric["id"],
                             "reference_id": self.reference_id},
                "evaluator_runtime": {"fingerprint": self.fingerprint}}

    def freeze(self, context):
        from multivac_rsi.artifacts import path_identity
        root = context.private_dir / "solver_checker"
        # Every split is frozen, the Agent-visible one included. Its instances
        # are staged into the Agent's workspace writable, so a Host score read
        # off that directory would measure whatever the Agent last left there;
        # the frozen copy is what an unbilled level scored on this split
        # measures. Freezing a split the Agent already holds a copy of
        # discloses nothing, and the digest to verify it against is already in
        # ``protocol["splits"]``, which covers every split.
        for split, ids in self.splits.items():
            for name in ids:
                shutil.copytree(self.data["instances"] / name, root / "splits" / split / name,
                                ignore=IGNORE_BYTECODE)
                if path_identity(root / "splits" / split / name)["sha256"] != self.protocol["splits"][split][name]:
                    raise ValueError("instance changed while freezing: " + name)
        # The frozen copy carries no bytecode, so its plain digest is comparable to
        # the ``source_identity`` the protocol recorded.
        shutil.copytree(self.data["checker"], root / "checker", ignore=IGNORE_BYTECODE)
        if path_identity(root / "checker")["sha256"] != self.protocol["checker_sha256"]:
            raise ValueError("checker changed while freezing")
        self.private = root
        (context.private_dir / "solver_checker_protocol.json").write_text(json.dumps(self.protocol, indent=2) + "\n")
        self._record_instance_fingerprints(context)
        solver = self.solver
        return {"metrics": [self.metric["id"], "feasible_rate", *(item["id"] for item in self.also)],
                "primary_metric": self.metric["id"],
                "aggregate": self.metric.get("aggregate", "mean"),
                "baseline_reference": self.reference_id, "candidate_kind": self.candidate_kind,
                "solver_entrypoint": self.entrypoint, "solver_argv": solver["argv"], "solver_output": solver["output"],
                "time_limit_s": solver["time_limit_s"], "timeout_after_s": solver["time_limit_s"] + solver["overrun_s"],
                "solver_cpu": solver["cpu"], "solver_mem_gb": solver["mem_gb"],
                "solver_isolation": "one instance per run; processes still running when the solver exits are killed",
                "checker_argv": self.checker["argv"], "score": self.metric["score"],
                "objective": self.metric["objective"], "infeasible_score": self.metric["infeasible_score"],
                "split_sizes": {split: len(ids) for split, ids in self.splits.items()},
                # No agent split means nothing is staged, so naming a staged
                # path in the inventory would describe a directory that is
                # never written.
                **({} if not self.split_names["agent"] else {
                    "dev_instances": "dev/instances", "dev_checker": "dev/checker",
                    # An objective score measures against nothing, so the Agent is
                    # handed no reference values: a record we copied once would be a
                    # claim about the state of the art that we would have to keep true.
                    **({} if self.metric["score"] == "objective"
                       else {"dev_references": "dev/references.json"})})}

    def restore(self, context):
        root = Path(context.private_dir) / "solver_checker"
        if root.is_symlink() or not root.is_dir():
            raise ValueError("retained solver_checker private directory is missing")
        self.private = root

    def stage(self, context, stage):
        if not self.split_names["agent"]:
            return
        dev = stage / "dev"
        from multivac_rsi_evals_solvers.solver_checker_backend import solver_view
        for name in self._agent_ids():
            # The Agent's copy is the solver's view: what its solver will receive, never more.
            view = solver_view(self.data["instances"] / name, self.checker_only, dev / "instances" / name)
            if view == self.data["instances"] / name:
                shutil.copytree(view, dev / "instances" / name, ignore=IGNORE_BYTECODE)
        shutil.copytree(self.data["checker"], dev / "checker", ignore=IGNORE_BYTECODE)
        if self.metric["score"] != "objective":
            references = {name: self.protocol["references"][name] for name in self._agent_ids()
                          if name in self.protocol["references"]}
            (dev / "references.json").write_text(json.dumps(references, indent=2) + "\n", encoding="utf-8")

    def bind(self, context, registry, workspace):
        from multivac_rsi.host import Host
        from multivac_rsi_evals_solvers.solver_checker_backend import SolverCheckerRunner, register_solver_checker_evaluation
        task = context.package.task_spec
        task = replace(task, budget=replace(task.budget, lease_count=self.limits["max_evaluator_leases"],
            max_concurrent_leases=max(task.budget.max_concurrent_leases, self.shards)))
        eval_dir = context.host.run_dir / "evaluator_host"
        eval_control = eval_dir / "control"
        eval_auth = eval_control / "authority.json"
        eval_resume = (
            bool(getattr(context.host, "resumed", False))
            and not eval_dir.is_symlink()
            and not eval_control.is_symlink()
            and eval_auth.is_file()
            and not eval_auth.is_symlink()
        )
        self.eval_host = Host.create(task, self.backend, eval_dir, resume=eval_resume)
        from multivac_rsi.execution_accounting import record_private_scope
        # Its own budget, so its leases are in its ledger; the root's says where.
        record_private_scope(context.host, self.eval_host, purpose="evaluator_host")
        runner = SolverCheckerRunner(self.eval_host, self.protocol, splits_root=self.private / "splits",
                                     checker_root=self.private / "checker")
        register_solver_checker_evaluation(registry, runner=runner, protocol=self.protocol)

    def candidate_digest(self, path):
        from multivac_rsi_evals_solvers.solver_checker_backend import validate_solver_program
        return validate_solver_program(path, kind=self.candidate_kind, entrypoint=self.entrypoint,
                                       max_bytes=self.limits["max_candidate_bytes"])

    def close(self, context):
        if self.eval_host is not None:
            self.eval_host.close()


def pin_source(root):
    """File digests of a prepared source, for a run config's ``sources.<name>.files``."""
    root = Path(root).resolve()
    return {path.relative_to(root).as_posix(): _file_sha256(path)
            for path in sorted(root.rglob("*"))
            if path.is_file() and not path.is_symlink() and not is_bytecode(path.relative_to(root))}


def write_checksums(root, folders=("instances", "checker"), files=("references.json", "splits.json"),
                    name="SHA256SUMS"):
    """Write a ``sha256sum``-format file covering the solver-checker data of a prepared source."""
    root = Path(root).resolve()
    paths = [root / rel for rel in files if (root / rel).is_file()]
    # Bytecode is not pinned: a source read once before ``finalize`` would otherwise
    # carry a ``.pyc`` in the manifest, which nothing afterwards can reproduce.
    paths += [item for folder in folders for item in source_files(root / folder) if item.is_file()]
    lines = [_file_sha256(item) + "  " + item.relative_to(root).as_posix()
             for item in paths]
    (root / name).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {name: hashlib.sha256((root / name).read_bytes()).hexdigest()}


def finalize_source(root, references=None, agent_split="dev"):
    """Write references.json (merged with ``references``), check it covers the Host splits, pin the source."""
    from multivac_rsi_evals_solvers.solver_checker_backend import (
        SolverCheckerError, reference_objective)
    root = Path(root).resolve()
    splits = json.loads((root / "splits.json").read_text(encoding="utf-8"))
    path = root / "references.json"
    values = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    values.update(references or {})
    known = {name for ids in splits.values() for name in ids}
    missing = sorted(name for split, ids in splits.items() if split != agent_split for name in ids if name not in values)
    if missing:
        raise ValueError("references lack Host split instances: " + ", ".join(missing))
    unknown = sorted(set(values) - known)
    if unknown:
        raise ValueError("references name instances no split holds: " + ", ".join(unknown))
    for name, value in sorted(values.items()):
        try:
            reference_objective(value)
        except SolverCheckerError as error:
            raise ValueError("reference for " + name + " is unusable: " + str(error)) from error
    path.write_text(json.dumps(dict(sorted(values.items())), indent=2) + "\n", encoding="utf-8")
    return write_checksums(root)


#: What a reference may carry beside its number, when the checker reports it.
_REFERENCE_DETAIL = ("saturations_rle", "saturations_decimal_places")


def _reference_record(result):
    """One reference as a frozen source may carry it.

    These fields and no others. A reference is pinned into the source and read
    on every evaluation, so it carries what scoring consults; folding in the
    rest of one checker run's output -- timings, segment counts -- would make
    the source's checksum, and so every task fingerprint derived from it,
    depend on numbers nothing reads.
    """
    record = {"objective": float(result["objective"])}
    for key in _REFERENCE_DETAIL:
        if key in result:
            record[key] = result[key]
    return record


def reference_values(options, *, source, solver, work, only=None, jobs=1, detail=False):
    """Run a trusted reference solver and the checker locally to fix reference objectives.

    This is a source-preparation step outside any run: it executes on the
    preparing machine, so only use solvers the preparer wrote or reviewed.
    The checker runs in place inside the source, so both programs run with
    ``PYTHONDONTWRITEBYTECODE=1``: a Python checker must not leave
    ``__pycache__`` in the folder that ``finalize`` then pins.
    """
    import os
    import subprocess
    from concurrent.futures import ThreadPoolExecutor
    from multivac_rsi_evals_solvers.solver_checker_backend import _last_json, _substitute
    source, solver, work = Path(source).resolve(), Path(solver).resolve(), Path(work).resolve()
    run, check = options["solver"], options["checker"]
    instances = source / options.get("instances_dir", "instances")
    names = sorted(only or [item.name for item in instances.iterdir() if item.is_dir()])

    def one(name):
        output = work / name / run["output"]
        output.parent.mkdir(parents=True, exist_ok=True)
        values = {"solver": solver, "instance": instances / name, "output": output, "threads": run.get("threads", 1),
                  "time_limit_s": run["time_limit_s"], "checker": source / options.get("checker_dir", "checker")}
        env = {**os.environ, "RSI_TIME_LIMIT_S": str(run["time_limit_s"]),
               "OMP_NUM_THREADS": str(run.get("threads", 1)), "PYTHONDONTWRITEBYTECODE": "1"}
        try:
            subprocess.run(_substitute(run["argv"], values), env=env, capture_output=True, check=True,
                           timeout=run["time_limit_s"] + run.get("grace_s", 30))
            checked = subprocess.run(_substitute(check["argv"], values), capture_output=True, text=True,
                                     env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
                                     timeout=check["timeout_s"])
        except (subprocess.SubprocessError, OSError) as error:
            return name, {"feasible": False, "reason": type(error).__name__}
        return name, _last_json(checked.stdout) or {"feasible": False, "reason": "checker_failed"}

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        results = dict(pool.map(one, names))
    measured = {name: r for name, r in results.items() if r.get("feasible") is True}
    failed = {name: r for name, r in results.items() if r.get("feasible") is not True}
    if detail:
        return {name: _reference_record(r) for name, r in measured.items()}, failed
    return {name: r["objective"] for name, r in measured.items()}, failed


def _main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(prog="python -m multivac_rsi_evals_solvers.solver_checker")
    commands = parser.add_subparsers(dest="command", required=True)
    pin = commands.add_parser("pin", help="print file digests of a prepared source")
    pin.add_argument("source")
    final = commands.add_parser("finalize", help="write references.json and SHA256SUMS; print the digest to pin")
    final.add_argument("source")
    final.add_argument("--references", help="JSON of {instance: objective} or the output of 'references'")
    refs = commands.add_parser("references", help="reference objectives from a trusted solver run locally")
    refs.add_argument("--config", required=True, help="run config whose solver-checker options to use")
    refs.add_argument("--source", required=True)
    refs.add_argument("--solver", required=True)
    refs.add_argument("--work", required=True, help="empty directory for solver outputs")
    refs.add_argument("--only", nargs="*")
    refs.add_argument("--jobs", type=int, default=1)
    refs.add_argument("--detail", action="store_true",
                      help="carry the fields a pool score compares beside each objective")
    args = parser.parse_args(argv)
    if args.command == "pin":
        print(json.dumps(pin_source(args.source), indent=2))
    elif args.command == "finalize":
        given = json.loads(Path(args.references).read_text(encoding="utf-8")) if args.references else {}
        print(json.dumps(finalize_source(args.source, given.get("references", given)), indent=2))
    else:
        config = json.loads(Path(args.config).read_text(encoding="utf-8"))
        options = config["task_setup"]["options"]["evaluation"]["options"]
        values, failed = reference_values(options, source=args.source, solver=args.solver, work=args.work,
                                          only=args.only, jobs=args.jobs, detail=args.detail)
        print(json.dumps({"references": values, "failed": failed}, indent=2, sort_keys=True))


if __name__ == "__main__":
    _main()
