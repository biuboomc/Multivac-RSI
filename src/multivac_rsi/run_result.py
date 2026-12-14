"""One file that says what a finished run delivered: ``control/result.json``.

An outside harness that submitted a run needs four answers when it ends, and
before this they were spread over half a dozen records in three formats: which
candidate the run ended with (and where its bytes are), what it scored on the
held-out set against the baseline measured in the same run, why that candidate
and not another, and whether the run itself says it succeeded.

Everything here is **read** from records the run already wrote -- nothing is
measured, re-scored or inferred from logs:

* ``control/monitor_result.json``: the verdict (``ok``/``stop``) and the task
  finalization (selected attempt, in-run baseline, recorded candidate digest);
* ``final_evaluation/`` or ``formal_evaluation/``: the held-out receipts of the
  selected candidate and of the baseline, with the scale each was measured at;
  beside them, what those numbers cannot see -- the task package's
  ``known_gameable_surface`` (from the finalization, else the frozen
  ``task_spec.json``) and the practice-carryover scan of the final candidates
  (``practice_carryover.json``, ``multivac_rsi.practice_carryover``) -- quoted only
  when the run has them;
* ``heval/``: the frozen candidate bytes, the gate receipt of the selected
  attempt and the selection record;
* ``monitor_trajectory.jsonl``: who designated the candidate and the gate
  feedback it got;
* ``agent_process/report.json``: whether the Agent's own native trajectory was
  retained -- the evidence behind any claim about how the Agent worked;
* ``control/layer/`` and ``children/*/child.json``: for a layer stack, the L0
  run underneath (whose candidate and verdict are the run's result) and the
  upper layer's selected change to the lower layer's algorithm -- the
  *strategy*.

The one number computed here is the candidate's content digest, with the same
function the monitor used to record it (``multivac_rsi.monitor.payload_digest``), so
``digest_verified`` says the bytes on disk are the bytes that were scored.

Candidate kinds: ``harness`` (code/prompt/solver the task evaluates), ``weights``
(the evaluation trained or loaded weights from it, as the finalization's
artifact provenance records), ``reference`` (no candidate beat the run's
reference and the Agent kept it: no improvement), ``strategy`` (an upper
layer's modified lower-layer algorithm), ``unknown`` (the run recorded a kind
this reader does not know, or none: never guessed). Every attempt kind maps
explicitly (``KIND_OF``). A layer stack delivers its L0 candidate as
``candidate`` and the top layer's selected change as ``strategy``.
"""

from __future__ import annotations

import json
import os
import time
import uuid
from pathlib import Path

from multivac_rsi import outcome_classes
from multivac_rsi import legacy_identifiers

SCHEMA_VERSION = "multivac_rsi.run_result.v1"
#: Where a run's own result is written when its controller ends.
RESULT_FILE = Path("control") / "result.json"
#: Held-out roots, in the order they are preferred (one run writes one of them).
HELD_OUT_ROOTS = ("final_evaluation", "formal_evaluation")
#: What a receipt records about the set it was measured on (see run_facts.SCALE).
SCALE = ("split", "instances", "score", "phase", "samples")
MEASURED = ("metric", "direction", "n", "stderr", "stderr_kind")
EVALUATOR_RECEIPT = "private_replay_receipt.json"
#: ``multivac_rsi.eval_levels.SAME_CANDIDATE_FILE``: a final label evaluated once, as another label.
SAME_CANDIDATE_FILE = "same_candidate.json"
#: Beside a receipt, and under control/: the observation configuration's digest
#: (``multivac_rsi.observation.RECEIPT_FILE`` / ``RECORD_PATH``).
OBSERVATION_FILE = "observation.json"
#: Trajectory events this reader keeps, by attempt.
#: The Host's hand-over designations, one per trigger (``ConfiguredTaskSetup``).
HANDOVER_EVENTS = ("budget_handover_designated", "deadline_handover_designated",
                   "operator_handover_designated", "plateau_handover_designated",
                   "session_handover_designated", "unselected_fallback_designated")
TRAJECTORY_EVENTS = ("designated_candidate", "task_fixed_final_protocol", "request_final", "last_result",
                     *HANDOVER_EVENTS)
HANDOVER_FIELDS = ("trigger", "agent_stop", "session_stop", "select", "gate_score", "gate_metric",
                   "gate_split", "scored_attempts", "completed_attempts")
GROUNDS_CHARS = 1200
#: Every attempt kind a run records, by the **family** of result it delivers. A
#: kind missing here is reported ``unknown``, never defaulted.
#:
#: The family is not the attempt kind. A gate, an ``eval submit-attempt --kind``
#: and an evaluation target all name the exact kind -- ``agent_harness`` for a
#: Harbor harness candidate -- and the result reports ``harness`` for it, with
#: ``candidate_attempt_kind`` beside it holding the kind itself. The two names
#: are one thing, and this mapping is the relation between them.
KIND_OF = {
    "reference": "reference",
    "weights": "weights", "final_model": "weights",
    "harness": "harness", "agent_harness": "harness", "layer_harness": "harness",
    "solver_program": "harness", "source_patch": "harness", "source_solver": "harness",
    "code": "harness", "prompt": "harness", "answers": "harness", "checked_plans": "harness",
}
#: The gate session's own state: its bound references (``EvalBroker._persist_state``).
BROKER_STATE = Path("heval") / "broker_state.json"
#: The Agent session's own record, which every transport writes at session end
#: (``multivac_rsi.agent_process.finish_session``).
SESSION_REPORT = Path("agent_process") / "report.json"
#: And the same record for each episode of a resumed run. The two layouts are
#: the ones ``multivac_rsi.run_resume`` accepts: ``control/resumes/<digest>`` and
#: ``control/resumes/<digest>/retry-NNNN``.
EPISODE_REPORTS = ("control/resumes/*/agent_process/report.json",
                   "control/resumes/*/retry-*/agent_process/report.json")
#: A run has a handful of Agent sessions; this only bounds a pathological tree.
MAX_SESSIONS = 32
#: The frozen task spec, which carries the Agent's iteration budget beside what
#: the task package declared (``multivac_rsi.iteration_stop.budget_record``).
TASK_SPEC = Path("task_spec.json")


def _load(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _jsonl(path: Path):
    try:
        with path.open(encoding="utf-8", errors="replace") as stream:
            for line in stream:
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if isinstance(row, dict):
                    yield row
    except OSError:
        return


def _number(value):
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _hex(value):
    """A full sha256 hex digest, or None (16-char prefixes are not digests)."""
    if isinstance(value, str):
        value = value.removeprefix("sha256:")
        if len(value) == 64 and all(c in "0123456789abcdef" for c in value):
            return value
    return None


class _Paths:
    """Paths relative to the top run, so the file reads the same wherever it is copied."""

    def __init__(self, top: Path):
        self.top = top
        self.read: list[str] = []

    def rel(self, path: Path | None) -> str | None:
        if path is None:
            return None
        try:
            return str(Path(path).relative_to(self.top))
        except ValueError:
            return str(path)

    def load(self, path: Path):
        data = _load(path)
        if data is not None:
            self.read.append(self.rel(path))
        return data


# ---- the run underneath ---------------------------------------------------
def _layer_child(run: Path) -> Path | None:
    """The latest layer child's run directory, when this run is a layer stack."""
    if not (run / "control" / "layer").is_dir() or not (run / "children").is_dir():
        return None
    best = None
    for entry in sorted((run / "children").iterdir()):
        child = _load(entry / "child.json")
        if not isinstance(child, dict) or child.get("purpose", "layer") != "layer":
            continue
        key = _number(child.get("started_at")) or 0.0
        where = entry / "run"
        if not where.is_dir() and isinstance(child.get("run_dir"), str):
            where = Path(child["run_dir"])
        if best is None or key >= best[0]:
            best = (key, where, child)
    return None if best is None else best[1]


def _last_generation(run: Path) -> Path | None:
    """A self-iteration chain's result generation, when the run is one.

    It is the chain's incumbent from ``chain.json``: the last generation that
    promoted, so a rejected slot after it -- which ``on_not_promoted:
    continue_from_incumbent`` leaves at the end of a chain -- is not the
    result. A chain whose incumbent is not one of its own generations (none
    promoted yet, or it is still the external parent it started from) has no
    generation result. A chain recorded before ``incumbent`` existed keeps its
    highest ``gen<k>``.
    """
    root = run / "generations"
    if (run / "control" / "monitor_result.json").is_file() or not root.is_dir():
        return None
    chain = _load(run / "control" / "self_iteration" / "chain.json")
    if isinstance(chain, dict) and "incumbent" in chain:
        incumbent = chain["incumbent"] if isinstance(chain["incumbent"], dict) else {}
        where = incumbent.get("run_dir")
        if not isinstance(where, str):
            return None
        # By name, so a run directory that was moved still finds its generation.
        name = Path(where).name
        found = root / name
        inside = Path(where).parent.name == "generations" and Path(where).parent.parent.name == run.name
        if not (inside or Path(where).resolve() == found.resolve()) or not name.startswith("gen") or not found.is_dir():
            return None
        return found
    found = [(int(p.name[3:]), p) for p in root.iterdir()
             if p.name.startswith("gen") and p.name[3:].isdigit() and p.is_dir()]
    return max(found)[1] if found else None


def bottom_run(run: Path) -> tuple[Path, list[Path]]:
    """The run whose candidate is the result, and the stack above it (top first)."""
    chain = [run]
    current = run
    for _ in range(16):  # a stack is a handful of layers; this only bounds a cycle
        below = _layer_child(current) or _last_generation(current)
        if below is None:
            break
        chain.append(below)
        current = below
    return current, chain[:-1]


# ---- the pieces -------------------------------------------------------------
def _verdict(run: Path, paths: _Paths) -> dict:
    monitor = paths.load(run / "control" / "monitor_result.json")
    out = {"run": paths.rel(run) if run != paths.top else ".", "recorded": isinstance(monitor, dict)}
    if isinstance(monitor, dict):
        out.update(ok=monitor.get("ok") is True, stop=monitor.get("stop"))
        if monitor.get("agent_stop") is not None:
            out["agent_stop"] = monitor["agent_stop"]
        if monitor.get("failure_stage") is not None:
            out["failure_stage"] = monitor["failure_stage"]
        from multivac_rsi.monitoring.runtime import recorded_ending
        ending = recorded_ending(monitor)
        if ending is not None:
            # As finalization recorded it; never inferred here.
            out["ending"] = ending
    else:
        out.update(ok=None, stop=None)
    failure = paths.load(run / "control" / "runtime_failure.json")
    if isinstance(failure, dict) and failure.get("error_type"):
        out["failure_type"] = str(failure["error_type"])
        # The text only when the controller kept it: written by platform or
        # plugin code and already redacted by real secret values (multivac_rsi.failure_text).
        if isinstance(failure.get("error"), str):
            out["failure_error"] = failure["error"]
    child = _load(run.parent / "child.json") if run.name == "run" else None
    if isinstance(child, dict) and legacy_identifiers.current(child.get("schema_version", "")).startswith("multivac_rsi.child_run"):
        out["child_state"] = child.get("state")
    return out


def _trajectory(run: Path) -> dict:
    """attempt id -> {event: last row} for the few events a result needs."""
    found: dict = {}
    for row in _jsonl(run / "monitor_trajectory.jsonl"):
        event = row.get("event")
        if event not in TRAJECTORY_EVENTS:
            continue
        attempt = row.get("source_attempt_id") if event == "designated_candidate" else row.get("attempt_id")
        if isinstance(attempt, str):
            found.setdefault(attempt, {})[event] = row
    return found


def _receipt(path: Path, paths: _Paths) -> dict | None:
    payload = paths.load(path)
    if not isinstance(payload, dict):
        return None
    rich = payload
    if path.name == "receipt.json":
        beside = _load(path.parent / EVALUATOR_RECEIPT)
        if isinstance(beside, dict):
            rich = beside
    meta = payload.get("metadata") if isinstance(payload.get("metadata"), dict) else {}
    metrics = payload.get("metrics") if isinstance(payload.get("metrics"), dict) else {}
    if not metrics and isinstance(rich.get("metrics"), dict):
        metrics = rich["metrics"]
    scale = {name: rich[name] for name in SCALE if name != "score" and name in rich}
    scale.update({name: meta[name] for name in SCALE if name in meta})
    scale.update({name: rich[name] for name in MEASURED if name in rich})
    out = {"receipt": paths.rel(path), "metrics": dict(metrics),
           "scale": {k: v for k, v in scale.items() if not isinstance(v, (dict, list))},
           "evaluator": payload.get("evaluator_fingerprint")}
    # Not what the number measured but what produced it: an evaluation with a
    # choice of mechanisms names the one it used (a candidate harness delivered
    # as a system prompt, as agent skills, or rendered into the task
    # instruction). Two mechanisms are two protocols, so a reader comparing two
    # scores has to be able to see which is which without the run directory.
    if meta.get("delivery"):
        out["delivery"] = str(meta["delivery"])
    if isinstance(meta.get("judge_identity"), dict):
        out["judge_identity"] = dict(meta["judge_identity"])
    if isinstance(meta.get("judge_dispersion"), dict):
        out["judge_dispersion"] = dict(meta["judge_dispersion"])
    # Beside the score, never in it: how many items were measured and how many
    # were a timeout, no answer, a rejected answer or an error that the score
    # averaged in as its penalty value, and the mean over the measured ones
    # alone (``multivac_rsi.outcome_classes``). An evaluation that does not
    # classify its items reads ``unclassified`` here; nothing is guessed.
    out["outcomes"] = outcome_classes.report(meta)
    # A channel fed the evaluated thing: the score is one of this observation
    # configuration's, and is compared only with others that carry the same digest.
    observed = _load(path.parent / OBSERVATION_FILE)
    if isinstance(observed, dict) and observed.get("digest"):
        out["observation_digest"] = observed["digest"]
    return out


def _label_receipt(root: Path, label: str, paths: _Paths) -> dict | None:
    """A final label's receipt, following ``same_candidate.json`` to the label that measured it."""
    same = _load(root / label / SAME_CANDIDATE_FILE)
    first = same.get("same_candidate_as") if isinstance(same, dict) else None
    at = same.get("receipt_dir") if isinstance(same, dict) else None
    if isinstance(first, str) and first and "/" not in first and first != label:
        # The marker names the label whose measurement this is, and the
        # directory that measurement wrote. With ``final.repeats`` the two
        # differ: ``selected.repeat-2`` was measured as
        # ``generation_harness.repeat-2``, not as repeat 1 of it.
        where = at if isinstance(at, str) and at and "/" not in at else first
        item = _receipt(root / where / "receipt.json", paths)
        return None if item is None else {**item, "same_candidate_as": first}
    return _receipt(root / label / "receipt.json", paths)


def _repeat_dirs(root: Path, label: str) -> list[str]:
    """``label.repeat-2`` .. ``label.repeat-k``, in repeat order."""
    found = []
    for entry in root.iterdir():
        suffix = entry.name.partition(label + ".repeat-")[2] if entry.is_dir() else ""
        if suffix.isdigit() and entry.name.startswith(label + ".repeat-"):
            found.append((int(suffix), entry.name))
    return [name for _index, name in sorted(found)]


def _label_measurement(root: Path, label: str, paths: _Paths, finalization: dict) -> dict | None:
    """One final label as the protocol judged it: the mean over its repeats, each repeat beside it.

    A protocol with ``final.repeats`` measures a label k times and hands
    selection and promotion the mean of the k. Reading only the label's own
    directory reports repeat 1 as if it were the number the run acted on, and
    reading ``label.repeat-k`` as further labels reports one arm k times as k
    baselines. So the k are read together: the recorded mean is the label's
    metrics, with every per-repeat value and the spread beside it.
    """
    first = _label_receipt(root, label, paths)
    extra = _repeat_dirs(root, label)
    if first is None or not extra:
        return first
    rounds = [first] + [item for item in (_label_receipt(root, name, paths) for name in extra)
                        if item is not None]
    out = {**first, "repeats": len(rounds),
           "repeat_metrics": [dict(item.get("metrics") or {}) for item in rounds],
           "repeat_receipts": [item.get("receipt") for item in rounds]}
    means = (finalization.get("metrics") or {}).get(label) if isinstance(finalization, dict) else None
    if isinstance(means, dict) and means:
        # What selection and promotion read, as the run recorded it.
        out["metrics"] = dict(means)
        out["metrics_are"] = "mean of %d measurements" % len(rounds)
    spread = (finalization.get("metric_spread") or {}).get(label) if isinstance(finalization, dict) else None
    if isinstance(spread, dict) and spread:
        out["metric_spread"] = dict(spread)
    return out


def _held_out(run: Path, finalization: dict, paths: _Paths) -> dict | None:
    for root_name in HELD_OUT_ROOTS:
        root = run / root_name
        if not root.is_dir():
            continue
        selected = _label_measurement(root, "selected", paths, finalization)
        baselines = []
        for entry in sorted(root.iterdir()):
            if entry.is_dir() and entry.name != "selected" and ".repeat-" not in entry.name and (
                    (entry / "receipt.json").is_file() or (entry / SAME_CANDIDATE_FILE).is_file()):
                # A repeat of a label is one of that label's own measurements,
                # read with it below, not a further arm to compare against.
                item = _label_measurement(root, entry.name, paths, finalization)
            elif entry.is_file() and entry.name.endswith("_receipt.json") and "baseline" in entry.name:
                item = _receipt(entry, paths)
            else:
                continue
            if item is not None:
                baselines.append({"label": entry.name.removesuffix("_receipt.json"), **item})
        scalars = {key: value for key, value in finalization.items()
                   if key in ("score", "baseline_score", "accuracy_gain", "samples") and _number(value) is not None}
        in_run = finalization.get("metrics") if isinstance(finalization.get("metrics"), dict) else None
        if selected is None and not baselines and not scalars:
            continue
        found = {"root": root_name, "selected": selected, "baselines": baselines,
                 "finalization": scalars or None, "finalization_metrics": in_run}
        # Next to the scores, what they cannot see. Only when present, so the
        # result of every other run keeps exactly the shape it had.
        surface = _gameable_surface(run, finalization, paths)
        if surface is not None:
            found["known_gameable_surface"] = surface
        carryover = _practice_carryover(root, finalization, paths)
        if carryover is not None:
            found["practice_carryover"] = carryover
        # Whether "held out" is: the key keeps its name for every reader, and
        # this says when the final split is one the run practised on (AIME26
        # ``full_30_2026``). A reading only; nothing selects on it.
        from multivac_rsi.run_facts import split_reuse
        found["split_reuse"] = split_reuse(run)
        return found
    return None


def _gameable_surface(run: Path, finalization: dict, paths: _Paths) -> str | None:
    """The package's own account of what its scores cannot tell apart, verbatim."""
    surface = finalization.get("known_gameable_surface")
    if not isinstance(surface, str):
        spec = paths.load(run / TASK_SPEC)
        extra = spec.get("extra") if isinstance(spec, dict) else None
        surface = extra.get("known_gameable_surface") if isinstance(extra, dict) else None
    return surface if isinstance(surface, str) and surface.strip() else None


def _practice_carryover(root: Path, finalization: dict, paths: _Paths) -> dict | None:
    """What the final candidates carry of the practised instances: the record's report, else the finalization's."""
    from multivac_rsi.practice_carryover import REPORT_FILE, summary
    report = paths.load(root / REPORT_FILE)
    if isinstance(report, dict) and isinstance(report.get("candidates"), dict):
        try:
            return {"report": paths.rel(root / REPORT_FILE), "declared_by": report.get("declared_by"),
                    "candidates": {str(label): summary(item) for label, item in report["candidates"].items()
                                   if isinstance(item, dict)}}
        except (KeyError, TypeError, AttributeError):
            pass
    recorded = finalization.get("practice_carryover")
    return recorded if isinstance(recorded, dict) else None


def _kind(run: Path, finalization: dict, selection_kind=None) -> str:
    """The result kind of the selected candidate, mapped explicitly from its attempt kind.

    A kept reference is ``reference`` whatever the evaluation trains: it was
    not trained (v02gpu-c2-aime26-20261117a reported it as ``harness``). Weights
    evidence makes any other selection ``weights``: a run that selected merged
    weights from a harness-trained candidate was otherwise reported as harness.
    Otherwise the attempt kind maps through ``KIND_OF``; a kind it does not
    name, or no recorded kind at all, is ``unknown``.
    """
    if selection_kind == "reference":
        return "reference"
    if selection_kind == "weights":
        return "weights"
    provenance = finalization.get("artifact_provenance")
    if isinstance(provenance, dict):
        candidate = provenance.get("candidate")
        if isinstance(candidate, dict) and (candidate.get("weight_hashes") or candidate.get("checkpoints")):
            return "weights"
    kinds = {}
    for row in _jsonl(run / "control" / "objects" / "versions.jsonl"):
        manifest = row.get("manifest") if isinstance(row.get("manifest"), dict) else {}
        if row.get("author") == "agent" and manifest.get("kind"):
            kinds[row.get("object_id")] = manifest["kind"]
    if "weights" in kinds.values():
        return "weights"
    return KIND_OF.get(selection_kind, "unknown") if isinstance(selection_kind, str) else "unknown"


def _relocated(run: Path, path: Path):
    """A Host-frozen path the gate session recorded, found under this run directory.

    The record holds the absolute path at the time; a run directory that was
    moved or copied still has the bytes under its own ``heval/frozen_candidates``.
    """
    parts = path.parts
    if "frozen_candidates" in parts:
        local = run / "heval" / Path(*parts[parts.index("frozen_candidates"):])
        if local.exists():
            return local
    return path if str(path) not in ("", ".") else None


def _attempt_kind(state: dict, attempt: str):
    """The kind the gate session recorded for ``attempt``, when the selection file has none."""
    for row in state.get("history") or ():
        if isinstance(row, dict) and row.get("attempt_id") == attempt and isinstance(row.get("kind"), str):
            return row["kind"]
    return None


def _kept_reference(state: dict, attempt: str, selection: dict, finalization: dict):
    """``(reference_id, record)`` when the selected attempt is a reference the Host bound.

    Read from the gate session's own state: the reference whose scored attempt
    is the selected one. The selection file and the finalization only name it;
    a name that is not the bound reference of that attempt is no reference.
    """
    references = state.get("references") if isinstance(state.get("references"), dict) else {}
    found = [(rid, item) for rid, item in references.items()
             if isinstance(item, dict) and item.get("attempt_id") == attempt]
    if len(found) != 1:
        return None, None
    rid, item = found[0]
    named = {value for value in (selection.get("reference_id"), finalization.get("selected_reference_id"))
             if value is not None}
    if named - {rid}:
        return None, None
    return rid, item


def _candidate(run: Path, monitor: dict, events: dict, paths: _Paths) -> dict | None:
    from multivac_rsi.monitor import payload_digest
    finalization = monitor.get("task_finalization") if isinstance(monitor.get("task_finalization"), dict) else {}
    selection = paths.load(run / "heval" / "candidate_selection.json") or {}
    intent = {}
    for root_name in HELD_OUT_ROOTS:
        intent = paths.load(run / root_name / "selection_intent.json") or intent
    attempt = (finalization.get("selected_attempt_id") or finalization.get("attempt_id")
               or (selection.get("attempt_id") if selection.get("selected") else None)
               or intent.get("attempt_id"))
    if not isinstance(attempt, str):
        return None
    seen = events.get(attempt, {})
    recorded = (_hex(finalization.get("candidate_sha256")) or _hex(intent.get("candidate_sha256"))
                or _hex((seen.get("task_fixed_final_protocol") or {}).get("candidate_sha256")))
    if recorded is None:
        for root_name in HELD_OUT_ROOTS:
            receipt = _load(run / root_name / "selected" / "receipt.json") or {}
            recorded = recorded or _hex(receipt.get("model_fingerprint"))
    state = _load(run / BROKER_STATE)
    state = state if isinstance(state, dict) else {}
    selection_kind = selection.get("kind") if selection.get("kind") is not None else _attempt_kind(state, attempt)
    reference_id, bound = (_kept_reference(state, attempt, selection, finalization)
                           if selection_kind == "reference" or finalization.get("selected_reference_id")
                           else (None, None))
    if bound is not None:
        # The bytes are the reference's, frozen where the Host bound it.
        paths.read.append(paths.rel(run / BROKER_STATE))
        selection_kind = "reference"
        recorded = _hex(bound.get("candidate_sha256")) or recorded
        where = _relocated(run, Path(str(bound.get("path") or "")))
        candidates = [where] if where is not None and where.exists() else []
        options = candidates
    else:
        if selection_kind == "reference":
            selection_kind = None  # named a reference the Host did not bind for this attempt
        frozen = run / "heval" / "frozen_candidates" / attempt
        options = sorted(frozen.iterdir()) if frozen.is_dir() else []
        candidates = options + ([frozen] if frozen.is_dir() else [])
    chosen, digest = None, None
    for option in candidates:
        value = payload_digest(kind="", answers=None, path=option)
        if recorded is None or value == recorded:
            chosen, digest = option, value
            break
    if chosen is None and len(options) == 1:
        chosen = options[0]
        digest = payload_digest(kind="", answers=None, path=chosen)
    provenance = (finalization.get("artifact_provenance") or {}).get("candidate") \
        if isinstance(finalization.get("artifact_provenance"), dict) else None
    weights = provenance.get("weight_hashes") if isinstance(provenance, dict) else None
    return {"attempt_id": attempt, "kind": _kind(run, finalization, selection_kind),
            # The run keeps the recipe; these name the weights its evaluation built from it.
            **({"weight_hashes": weights} if isinstance(weights, dict) and weights else {}),
            "selection_kind": selection_kind,
            **({"reference_id": reference_id} if reference_id is not None else {}),
            "path": paths.rel(chosen), "is_dir": bool(chosen and chosen.is_dir()),
            "digest": f"sha256:{digest}" if digest else None,
            "recorded_digest": f"sha256:{recorded}" if recorded else None,
            "digest_verified": bool(digest and recorded and digest == recorded)}


def _acceptance(run: Path, monitor: dict, attempt: str | None, events: dict, paths: _Paths) -> dict:
    finalization = monitor.get("task_finalization") if isinstance(monitor.get("task_finalization"), dict) else {}
    seen = events.get(attempt or "", {})
    protocol = seen.get("task_fixed_final_protocol") or {}
    # The finalization report carries the hand-over when it succeeded; a final
    # protocol that then failed reports only its failure, so the journal's own
    # designation event is read as well -- one hand-over, whichever recorded it.
    fallback = finalization.get("fallback")
    if not isinstance(fallback, dict):
        fallback = next((seen[event] for event in HANDOVER_EVENTS if event in seen), None)
    handover = None
    if isinstance(fallback, dict):
        handover = {key: fallback.get(key) for key in HANDOVER_FIELDS if key in fallback}
    selection = _load(run / "heval" / "candidate_selection.json")
    if handover is None and isinstance(selection, dict) and selection.get("selected_by") == "host_fallback":
        handover = {"trigger": None, "select": "host_fallback"}
    feedback = seen.get("last_result") or {}
    gate = _receipt(run / "heval" / "evaluation_runs" / attempt / "receipt.json", paths) if attempt else None
    out = {"stop": monitor.get("stop"),
           "selection": selection,
           # Who chose the candidate, and what then measured it, as the run recorded them.
           # A hand-over (deadline, budget, session time, unselected fallback) is the Host's
           # designation of the gate's best, never the Agent's choice.
           "selected_by": ("host_handover" if handover else
                           protocol.get("research_owner") or ("agent" if seen.get("request_final") else None)),
           "handover": handover,
           "final_protocol": protocol.get("initiator"),
           "final_requested": bool((seen.get("request_final") or {}).get("ok")),
           "gate": gate,
           "gate_feedback": ({k: feedback[k] for k in ("aggregate", "improved", "improvement_ok", "evidence_ok") if k in feedback}
                             or None),
           "scope": finalization.get("scope")}
    return out


def _layer_story(run: Path, paths: _Paths) -> dict | None:
    """A layered run's rounds (gate scores) and its last selecting decision."""
    layer = run / "control" / "layer"
    if not layer.is_dir():
        return None
    history = paths.load(layer / "history.json") or {}
    rounds = [{"round": r.get("round"), "attempt_id": r.get("attempt_id"), "score": r.get("score")}
              for r in (history.get("rounds") or ()) if isinstance(r, dict)]
    decision = None
    for row in _jsonl(layer / "objects" / "decisions.jsonl"):
        if row.get("outcome") == "selected" and row.get("selected"):
            decision = row
    if decision is not None:
        paths.read.append(paths.rel(layer / "objects" / "decisions.jsonl"))
        decision = {"decision_id": decision.get("decision_id"), "selected": decision.get("selected"),
                    "considered": decision.get("considered"),
                    "grounds": str(decision.get("grounds") or "")[:GROUNDS_CHARS]}
    return {"run": paths.rel(run) if run != paths.top else ".", "layer_index": history.get("index"),
            "rounds": rounds, "decision": decision}


def _strategy(run: Path, story: dict | None, paths: _Paths) -> dict | None:
    """The upper layer's selected change to the algorithm below it."""
    if not story or not story.get("decision"):
        return None
    selected = story["decision"]["selected"]
    layer = run / "control" / "layer"
    for row in _jsonl(layer / "objects" / "versions.jsonl"):
        if row.get("version_id") != selected:
            continue
        manifest = row.get("manifest") if isinstance(row.get("manifest"), dict) else {}
        root = Path(str(manifest.get("root") or ""))
        return {"kind": "strategy", "version": selected, "object_kind": manifest.get("kind"),
                "path": paths.rel(root) if manifest.get("root") and root.exists() else None,
                "is_dir": root.is_dir(),
                "digest": f"sha256:{manifest['manifest_digest']}" if manifest.get("manifest_digest") else None,
                "digest_of": "improvement object manifest"}
    for row in _jsonl(layer / "versions" / "versions.jsonl"):
        if row.get("version") != selected:
            continue
        root = layer / "versions" / str(selected)
        return {"kind": "strategy", "version": selected, "object_kind": "harness",
                "initial": row.get("kind") == "initial",
                "path": paths.rel(root) if root.is_dir() else None, "is_dir": True,
                "digest": f"sha256:{row['sha256']}" if _hex(row.get("sha256")) else None,
                "digest_of": "layer version files"}
    return {"kind": "strategy", "version": selected, "path": None, "digest": None}


def _kept_outcome(candidate: dict, held_out: dict | None) -> dict:
    """What a run that kept its reference delivered: no improvement, and the measured gain.

    The gain is the selected label against the kept reference's own label on
    the held-out set: 0.0 when the two labels are one measurement (the final
    protocol evaluates the same bytes once), otherwise the measured difference
    of every metric both report.
    """
    reference_id = candidate.get("reference_id")
    out = {"reference_id": reference_id, "improvement_promoted": False, "gain": None, "gain_basis": None}
    selected = (held_out or {}).get("selected")
    if not isinstance(selected, dict):
        return out
    baseline = next((item for item in (held_out or {}).get("baselines") or ()
                     if item.get("label") == reference_id), None)
    if baseline is None:
        return out
    if baseline.get("same_candidate_as") == "selected" or selected.get("same_candidate_as") == reference_id:
        out.update(gain={name: 0.0 for name, value in (selected.get("metrics") or {}).items()
                         if _number(value) is not None},
                   gain_basis="same measurement")
        return out
    mine, theirs = selected.get("metrics") or {}, baseline.get("metrics") or {}
    out.update(gain={name: mine[name] - theirs[name] for name in sorted(set(mine) & set(theirs))
                     if _number(mine[name]) is not None and _number(theirs[name]) is not None},
               gain_basis="measured")
    return out


def _iteration_budget(run: Path, paths: _Paths) -> dict | None:
    """How much research this run gave the Agent, and what its package asked for.

    A run configuration may narrow a task package's declared iteration budget,
    and reading the result is where someone asks why a run that was meant to
    iterate did one round. Before this the answer was only in
    ``authority.json``, under a key that shared its name with the evaluation
    target's copy of the same policy.
    """
    spec = paths.load(run / TASK_SPEC)
    if not isinstance(spec, dict):
        return None
    extra = spec.get("extra")
    record = extra.get("agent_iteration_budget") if isinstance(extra, dict) else None
    if isinstance(record, dict) and record.get("effective"):
        return record
    # A run frozen before the record existed still has the budget itself.
    budget = extra.get("iteration_stop") if isinstance(extra, dict) else None
    return {"effective": dict(budget), "configured_as": "unrecorded"} if isinstance(budget, dict) and budget else None


def _agent_session_reports(run: Path) -> list[Path]:
    """Every Agent session record under ``run``, the run's own session first."""
    found = [run / SESSION_REPORT]
    for pattern in EPISODE_REPORTS:
        found.extend(sorted(run.glob(pattern)))
    return [path for path in found if path.is_file()][:MAX_SESSIONS]


def _trace_evidence(path: Path, paths: _Paths) -> dict | None:
    """What one Agent session's record says about keeping its own trajectory.

    Read from ``native_evidence`` in that session's ``report.json``, which the
    session end writes whenever the export was attempted -- every policy but
    ``disabled``. A session run under ``disabled`` has no such key and is not
    reported here, so the result of a run that keeps no trajectory on purpose
    keeps exactly the shape it had.

    ``retained`` is the one answer a reader needs, and it is true in two
    cases: the session's own export came back and was verified, or a
    mid-session snapshot stood in for it. The second is a complete archive of
    a *prefix* of the session and says so in ``from_snapshot`` and
    ``snapshot_is_prefix_of_session`` -- nothing here reports a prefix as the
    session's own export.

    When it is false, ``error_type`` says why. Under ``native_trace:
    optional`` that false was previously invisible: the export was attempted,
    nothing was kept, and the run finished reporting success with no field
    anywhere that an outside reader of ``result.json`` could read it from.
    """
    report = paths.load(path)
    native = report.get("native_evidence") if isinstance(report, dict) else None
    if not isinstance(native, dict):
        return None
    snapshot = native.get("snapshot") if isinstance(native.get("snapshot"), dict) else None
    out = {"session": paths.rel(path.parent),
           "session_id": native.get("session_id") or report.get("session_id"),
           "engine": native.get("engine") or report.get("harness"),
           # The configured agent.evidence.native_trace this session ran under.
           "mode": native.get("mode"),
           "retained": native.get("retained") is True or snapshot is not None,
           "from_snapshot": snapshot is not None,
           "archive_sha256": native.get("archive_sha256"),
           "native_records": native.get("native_records")}
    if isinstance(native.get("snapshots"), dict):
        counts = native["snapshots"]
        out["snapshots"] = {"requested": counts.get("requested") is True,
                            "written": counts.get("written"),
                            "failed": counts.get("failed"),
                            "last_error_type": counts.get("last_error_type")}
    if snapshot is not None:
        out["snapshot_is_prefix_of_session"] = snapshot.get("is_prefix_of_session") is True
        out["archive_sha256"] = snapshot.get("archive_sha256")
    if not out["retained"]:
        # The type and the fixed reason only. The export's own message stays in
        # the session's record, where it can name a path without being copied
        # into a file that is fetched and published.
        out["error_type"] = native.get("error_type")
        out["reason"] = native.get("reason")
    return out


def _checkpoint_evidence(path: Path, paths: _Paths) -> dict | None:
    """What one Agent session's record says about keeping its native checkpoint.

    Read from ``native_checkpoint`` in that session's ``report.json``, which
    the session end writes under every policy but ``disabled``. A
    ``not_applicable`` status is the engine declaring no checkpoint export --
    only DSH declares one -- and says so plainly rather than arriving as a
    bare ``retained: false`` that reads like a failure.
    """
    from multivac_rsi.harness_engine import CHECKPOINT_NOT_APPLICABLE
    report = paths.load(path)
    native = report.get("native_checkpoint") if isinstance(report, dict) else None
    if not isinstance(native, dict):
        return None
    status = native.get("status")
    out = {"session": paths.rel(path.parent),
           "engine": report.get("harness") if isinstance(report, dict) else None,
           "mode": native.get("mode"),
           "status": status,
           "retained": native.get("retained") is True,
           "applicable": status != CHECKPOINT_NOT_APPLICABLE,
           "archive_sha256": native.get("archive_sha256"),
           "minimum_seq": native.get("minimum_seq")}
    if not out["retained"]:
        out["error_type"] = native.get("error_type")
        out["reason"] = native.get("reason")
    return out


def _evidence(runs, paths: _Paths) -> dict | None:
    """Whether the Agent's own trajectory was kept, for every session this result covers.

    A claim about *how* an Agent reached its candidate -- that it fitted a
    model to measurements from its own earlier attempts, say -- has no evidence
    except that trajectory, and a reader who has only ``result.json`` could not
    tell whether it exists. ``retained`` is false here if any one session of
    the run lost its trajectory, and ``sessions_missing_trace`` names which.
    """
    reports = [path for run in runs for path in _agent_session_reports(run)]
    sessions = [item for item in (_trace_evidence(path, paths) for path in reports) if item is not None]
    checkpoints = [item for item in (_checkpoint_evidence(path, paths) for path in reports)
                   if item is not None]
    out: dict = {}
    if sessions:
        out["native_trace"] = {
            "retained": all(item["retained"] for item in sessions),
            "sessions_missing_trace": [item["session"] for item in sessions if not item["retained"]],
            "sessions": sessions}
    snapshots = [item["snapshots"] for item in sessions if isinstance(item.get("snapshots"), dict)]
    failing = [item for item in snapshots if int(item.get("failed") or 0) > 0]
    if snapshots:
        # A periodic snapshot that had been failing every interval for hours
        # and one that was never asked to run both produced no snapshot and
        # read identically, because ``at_rest`` discarded the writer's answer.
        out["trace_snapshots"] = {
            "failed": sum(int(item.get("failed") or 0) for item in snapshots),
            "written": sum(int(item.get("written") or 0) for item in snapshots),
            "requested": any(item.get("requested") for item in snapshots),
            "last_error_type": next((item.get("last_error_type") for item in reversed(failing)), None)}
    if checkpoints:
        applicable = [item for item in checkpoints if item["applicable"]]
        out["native_checkpoint"] = {
            "retained": bool(applicable) and all(item["retained"] for item in applicable),
            "applicable": bool(applicable),
            "sessions_missing_checkpoint": [item["session"] for item in applicable
                                            if not item["retained"]],
            "sessions": checkpoints}
    return out or None


# ---- the result -------------------------------------------------------------
def _weights_on_disk(run: Path) -> dict | None:
    """Every weight product still on the volume, and why each one was kept.

    The list a person needs in order to decide what to delete, produced by the
    platform rather than measured by hand afterwards: accept05-osworld-1125h
    ended holding 103.54 GiB of weights and nothing in its own result said so.
    A run that produced none has no such field, so every other result keeps
    exactly the shape it had.
    """
    from multivac_rsi import weight_sets
    census = weight_sets.census(run)
    return census.summary() if census.sets else None


def derive_result(run: Path) -> dict:
    """The result of a run directory, read from its records. Never writes."""
    run = Path(run).resolve()
    paths = _Paths(run)
    bottom, stack = bottom_run(run)
    top_verdict = _verdict(run, paths)
    layered = bottom != run and any((item / "control" / "layer").is_dir() for item in stack)
    verdict = _verdict(bottom, paths) if bottom != run else top_verdict
    monitor = _load(bottom / "control" / "monitor_result.json") or {}
    events = _trajectory(bottom)
    if events:
        paths.read.append(paths.rel(bottom / "monitor_trajectory.jsonl"))
    candidate = _candidate(bottom, monitor, events, paths) if monitor else None
    finalization = monitor.get("task_finalization") if isinstance(monitor.get("task_finalization"), dict) else {}
    held_out = _held_out(bottom, finalization, paths) if candidate else None
    acceptance = _acceptance(bottom, monitor, candidate and candidate["attempt_id"], events, paths)
    stories = [story for story in (_layer_story(item, paths) for item in stack) if story]
    if stories:
        acceptance["layers"] = stories
    strategy = _strategy(run, stories[0], paths) if stories and stories[0]["run"] == "." else None
    kind = candidate["kind"] if candidate else ("strategy" if strategy else None)
    kept = _kept_outcome(candidate, held_out) if candidate and candidate["kind"] == "reference" else None
    evidence = _evidence([*stack, bottom], paths)
    budget = _iteration_budget(bottom, paths)
    observation = _load(bottom / "control" / OBSERVATION_FILE)
    if isinstance(observation, dict):
        paths.read.append(paths.rel(bottom / "control" / OBSERVATION_FILE))
    result = {
        "schema_version": SCHEMA_VERSION,
        "run_id": run.name,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "ended": top_verdict["recorded"],
        "layered": layered,
        "verdict": {**verdict, "level": "L0" if layered else "run"},
        "run_verdict": top_verdict,
        # The family (``KIND_OF``), not the kind the gate used; that is below.
        "candidate_kind": kind,
        "candidate_attempt_kind": (candidate or {}).get("selection_kind"),
        # Plainly: the selection is the reference, so no improvement was promoted.
        "reference_selected": kept,
        "candidate": candidate,
        "held_out": held_out,
        "acceptance": acceptance,
        "strategy": strategy,
    }
    if evidence is not None:
        # Only a run that attempted the export has this; a run configured
        # ``native_trace: disabled`` keeps exactly the shape it had, so an
        # absent field is not read as absent evidence.
        result["evidence"] = evidence
    if budget is not None:
        # How many attempts the Agent was allowed, which layer set that, and
        # what the task package declared. A run that did one round when its
        # package asked for five says so here.
        result["agent_iteration_budget"] = budget
    weights = _weights_on_disk(run)
    if weights is not None:
        result["weights_on_disk"] = weights
    if isinstance(observation, dict):
        # Only a run whose package declares observations has one; the result
        # of every other run keeps exactly the shape it had.
        roles = ((observation.get("plan") or {}).get("roles") or {})
        result["observation"] = {"digest": observation.get("digest"),
                                 "channels": {role: [c.get("id") for c in item.get("channels") or ()]
                                              for role, item in roles.items()}}
        declined = {role: item["declines"] for role, item in roles.items() if item.get("declines")}
        if declined:
            # A run that declined a channel its package marks required says so
            # here: the held-out numbers beside it were measured by a role that
            # did not receive something the package calls essential.
            result["observation"]["declines"] = declined
    result["sources"] = sorted(set(paths.read))
    return result


def stage_result(run: Path, result, destination: Path | None = None):
    """Put the result in a temporary file and say where it belongs. Returns both paths.

    Split out from :func:`write_result` because of what the placement is
    guarded by. The run's own summary is written under the ownership lock
    (``run_takeover.write_if_owned``), and that lock held for the whole of
    ``write_result`` -- which is to say for ``derive_result``, reading the
    ledger, the monitor's result and every report target -- with every other
    ownership operation in the directory, every beat and every claim and every
    release, queued behind it. The critical section is one ``os.replace``; the
    reading and the staging belong outside it.
    """
    run = Path(run)
    target = Path(destination) if destination is not None else run / RESULT_FILE
    target.parent.mkdir(parents=True, exist_ok=True)
    # A pid is not unique: two controllers in different pid namespaces on one
    # node can both be pid 7, and the predecessor's ``finally`` would then
    # delete the successor's staged file -- whose ``os.replace`` fails. The
    # random half makes the name this process's alone.
    temporary = target.with_name(f".{target.name}.{os.getpid()}.{uuid.uuid4().hex[:12]}.tmp")
    temporary.write_text(json.dumps(result, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    return temporary, target


def write_result(run: Path, destination: Path | None = None) -> Path | None:
    """Write the result atomically: into the run's ``control/`` unless told where."""
    run = Path(run)
    if not run.is_dir():
        return None
    temporary, target = stage_result(run, derive_result(run), destination)
    os.replace(temporary, target)
    return target


def read_result(run: Path) -> dict:
    """The run's own result file when it wrote one, otherwise derived now."""
    recorded = _load(Path(run) / RESULT_FILE)
    if isinstance(recorded, dict) and legacy_identifiers.current(recorded.get("schema_version")) == SCHEMA_VERSION:
        return recorded
    return derive_result(Path(run))


__all__ = ["RESULT_FILE", "SCHEMA_VERSION", "bottom_run", "derive_result", "read_result", "write_result"]
