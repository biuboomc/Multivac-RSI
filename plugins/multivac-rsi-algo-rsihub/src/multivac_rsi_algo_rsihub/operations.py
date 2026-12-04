"""RSIHub's nine stages, adapted onto the six positions.

This is not a re-implementation of RSIHub's shape.  What is adapted is **what
each of its stages controls**, remapped onto operations the platform already
orders: :data:`~multivac_rsi.loop_structure.RSIHUB_STAGE_POSITIONS` places the nine
names, and these nine callables are what happens at those places.  A
configuration names them by stage, so the stage vocabulary stays theirs and the
positions stay ours.

The nine land in four of the six, and the two that take none are not
untidiness:

* ``EXPERIMENT`` is :data:`~multivac_rsi.loop_structure.FRAMEWORK_OWNED_POSITION`.
  Evaluating the candidate is framework-owned in RSIHub too, and is a stage
  name in neither framework.  The harness runs it, and it deposits
  :data:`~multivac_rsi.loop_structure.FRAMEWORK_OWNED_OUTPUT` for ``reflect``,
  ``gate`` and ``record`` to read.
* ``observe->change`` is unnamed by any of the nine.  Freedom is the absence of
  operations, so that hand-off stays the Agent's.

Three placements are the corrected ones
---------------------------------------

``rollout`` is at OBSERVE, not EXPERIMENT: it runs the parent and produces the
evidence ``analyze`` and ``mutate`` consume, so at EXPERIMENT it would run
after the mutation it informs.  ``validate`` is on change->experiment with
``novelty``, one phase on the uncommitted candidate before any evaluation.
``reflect`` is on experiment->observe, after the certified score, so it is
attributed to the round it reflects on.  Those three were wrong when the table
was first written from the stage names alone, and a run with the wrong table
exited zero with empty feedback in every round.

What these operations do **not** decide
---------------------------------------

The direction of the objective.  Nothing here compares two scores and calls one
better: ``select`` prefers the most recent version the platform's own gate
**accepted**, and ``gate`` reads that same verdict.  An algorithm ranking raw
numbers would have to know whether the metric is minimised and would be wrong
on half the tasks -- ``mean_lut_ratio`` is minimised, accuracy is not.

Every evaluation goes through ``evaluate``, the run's broker.  There is no
second path to the evaluator from here, so a probe lands unbilled in the
level's own receipt tree and a gate submission lands in the official history.
"""

from __future__ import annotations

import json

from pathlib import Path
from typing import Any, Mapping

from multivac_rsi.loop_operations.part_edit import (
    ask_for_text,
    per_task_lines,
    PartEditRefused,
    already_staged,
    declaration_of,
    digest,
    mutable_part,
    part_path,
    full_target_text,
    read_target,
    remember_staged,
    last_reply,
    require_text,
    stage_candidate,
    strip_markdown_code_fence,
    target_inside,
)

#: What ``mutate`` stages its proposal as, relative to the broker's workroot.
CANDIDATE_NAME = "rsihub-candidate"

#: What ``rollout`` stages the unchanged parent as, so the parent and the
#: candidate are measured the same way.
PARENT_NAME = "rsihub-parent"

StageRefused = PartEditRefused


def _candidate_path(candidate) -> str:
    """The workspace-relative path of a candidate, stated either way.

    A candidate is a path, or a mapping whose ``path`` is one -- the mapping
    form is what lets the operation that staged it also name the surface it
    changed, which a task may require of every submission.
    """
    if isinstance(candidate, Mapping):
        return str(candidate.get("path") or "")
    return str(candidate)


def _part(call: Mapping[str, Any]):
    declaration = declaration_of(call)
    part = mutable_part(declaration)
    source = part_path(call, declaration, part)
    return declaration, part, source, target_inside(call, source)


def _unbilled_level(call: Mapping[str, Any]) -> str | None:
    """An unbilled level this run declared, or None -- never a silent bill.

    Read from the level's own ``billed`` flag rather than from its name.
    ``gate`` is the billed level the broker has always performed, but a run
    may declare a billed level under any name it likes, and handing such a
    level to the algorithm as its free probe would bill every measurement
    the algorithm believed was free. A caller that supplies bare names has
    said nothing about billing, so for those the name is all there is to go
    on and the old reading stands.
    """
    levels = call.get("levels") or ()
    pairs = (levels.items() if isinstance(levels, Mapping)
             else ((name, None) for name in levels))
    for name, level in pairs:
        billed = getattr(getattr(level, "access", None), "billed", None)
        if billed is False or (billed is None and str(name) != "gate"):
            return str(name)
    return None


# ------------------------------------------------------------------- observe

def select(call: Mapping[str, Any]) -> dict[str, Any]:
    """Choose the parent this lap derives from.

    The most recent version the platform's gate accepted, else the object as it
    currently stands.  Preferring *accepted* over the best raw number is what
    keeps this stage out of the business of knowing the objective's direction.
    """
    declaration = declaration_of(call)
    ledger = call["ledger"]
    chosen = None
    for version in ledger.versions(declaration.object_id):
        if any(bool((row.detail or {}).get("accepted"))
               for row in ledger.results(version.version_id)):
            chosen = version
    if chosen is None:
        return {"parent": {"object_id": declaration.object_id, "version_id": None,
                           "reason": "no accepted version yet; the object as it stands"}}
    return {"parent": {"object_id": declaration.object_id,
                       "version_id": chosen.version_id,
                       "produced_by": chosen.produced_by}}


def analyze(call: Mapping[str, Any]) -> dict[str, Any]:
    """Diagnose the parent: what is weak, in the model's words.

    Reads the part as it stands and the feedback the last lap left behind, and
    asks for a diagnosis -- the output ``mutate`` consumes, which is why it
    sits at OBSERVE.
    """
    _, part, source, target = _part(call)
    text, truncated = read_target(call, source, target)
    parent = dict(call["inputs"].get("parent") or {})
    # The previous lap's feedback. It lives in ``state``, the run's own handle
    # that every call of every lap shares, and not in a declared input: a name
    # a later position produces is not in hand when the lap begins, so
    # declaring it would fail the first lap outright, and declaring it
    # ``available`` would say it was handed over from outside -- which it was
    # not. This is a cycle remembering its own last round.
    feedback = str((call.get("state") or {}).get("feedback") or "").strip()

    prompt = ["The text below is the part of a system that may be changed.",
              "Say, in at most six sentences, what is most likely holding its",
              "score back. Name specifics from the text; propose no fix yet.",
              "", "--- " + (target or part.name) + " ---", text]
    if feedback:
        prompt += ["", "--- what the last round's result said ---", feedback]
    diagnosis = call["model"].complete("\n".join(prompt), max_tokens=800)
    return {"analysis": {"stage": "analyze", "part": part.name, "file": target,
                         "parent_version": parent.get("version_id"),
                         "saw_truncated_text": truncated,
                         "had_feedback": bool(feedback),
                         "text": diagnosis.strip()}}


def rollout(call: Mapping[str, Any]) -> dict[str, Any]:
    """Produce this lap's evidence by evaluating the parent, unbilled.

    When the run declared no unbilled level this reports the refusal rather
    than submitting: a stage that quietly spent the gate to get its own
    evidence would bill the run for a measurement nobody asked for.
    """
    level = _unbilled_level(call)
    if level is None:
        return {"evidence": {"stage": "rollout", "performed": False,
                             "reason": "this run declared no unbilled invocation "
                                       "level, so rollout has no way to measure "
                                       "the parent without billing the gate"}}
    _, part, source, target = _part(call)
    # The parent is staged to be measured, not to be shown to a model, so it
    # is written whole: ``read_target``'s windowed text would stage a long
    # program with its tail cut off and report the score as the parent's.
    staged = stage_candidate(call, source, target,
                             full_target_text(call, source, target), PARENT_NAME)
    out = call["evaluate"](path=staged, level=level,
                           changed_surface=part.role.value,
                           rationale="RSIHub rollout: the parent's own score")
    rows = list(out.get("candidates") or ())
    metrics = rows[0].get("metrics") if rows else None
    # The rows the task's ``feedback: per_task`` declaration makes available.
    # The broker attaches them to the candidate when the level's granularity
    # allows it -- PROBE_LEVEL's does -- and they were being dropped here.
    instances = (rows[0].get("per_task") if rows else None) or {}
    # ``reflect`` runs after the gate and has to be able to say whether the
    # score moved at all.  The unchanged part's own number is measured here
    # and nowhere else in the lap, so it travels forward the same way
    # feedback does -- through the run state, not a declared input.
    state = call.get("state")
    if isinstance(state, dict) and metrics:
        state["parent_metrics"] = dict(metrics)
    if isinstance(state, dict) and instances:
        state["parent_per_task"] = dict(instances)
    return {"evidence": {"stage": "rollout", "performed": True, "level": level,
                         "part": part.name, "billed": out.get("billed"),
                         "metrics": metrics, "status": out.get("status"),
                         "per_task": dict(instances) or None,
                         "instances_measured": len(instances)}}


# -------------------------------------------------------------------- change

def mutate(call: Mapping[str, Any]) -> dict[str, Any]:
    """Propose the candidate: one replacement of the part's target file.

    The whole part is staged, because that is what the evaluator runs; what the
    model rewrites is the one file configuration named.  This is the stage that
    has to call a model, and the one a configured loop could not perform at all
    before ``services["model"]`` existed.
    """
    _, part, source, target = _part(call)
    text, truncated = read_target(call, source, target)
    analysis = str((call["inputs"].get("analysis") or {}).get("text") or "").strip()
    evidence = call["inputs"].get("evidence") or {}

    prompt = ["Rewrite the file below so that it scores better.",
              "Return the complete replacement text and nothing else:",
              "no commentary, no code fence, no explanation.",
              "", "--- " + (target or part.name) + " ---", text]
    if analysis:
        prompt += ["", "--- the diagnosis to address ---", analysis]
    if evidence.get("performed"):
        prompt += ["", "--- the parent's own measured result ---",
                   str(evidence.get("metrics"))]
        # Aggregate alone cannot say which instances are weak, so a rewrite
        # aimed at one of them has nothing to aim with. This is the evidence
        # channel ``feedback: per_task`` opens.
        prompt += per_task_lines(evidence.get("per_task"))

    # The monitor refuses an identical payload resubmitted, and a model asked a
    # second time from nearly the same prompt answers nearly the same thing: on
    # epfl6 round 2 returned round 1's bytes exactly, and the lap spent its
    # whole observe and change block to be told so at the gate. So the repeat
    # is checked here and the model is asked again, once, told what not to
    # repeat -- the mechanism ``flashrsi.evolve`` already uses for its own
    # population.
    seen = set(already_staged(call))
    attempts = []
    what = "the replacement of " + (target or part.name)
    proposed, calls = ask_for_text(call["model"], prompt, max_tokens=8000,
                                   what=what)
    proposed = strip_markdown_code_fence(proposed, target=target or source.name)
    attempts.append(digest(proposed))
    if attempts[-1] in seen:
        again = prompt + ["", "--- already submitted in an earlier round, so do "
                          "not return it again ---", proposed[:2000]]
        proposed, more = ask_for_text(call["model"], again, max_tokens=8000,
                                      what=what)
        proposed = strip_markdown_code_fence(proposed, target=target or source.name)
        calls += more
        attempts.append(digest(proposed))

    # An empty answer is never a proposal: staging it writes an empty file
    # that scores infeasible on any task, which reads as a bad program rather
    # than as no program.
    proposed = require_text(proposed, what, reply=last_reply(call["model"]))
    mark = digest(proposed)
    attempts[-1] = mark
    fresh = remember_staged(call, mark)
    staged = stage_candidate(call, source, target, proposed, CANDIDATE_NAME)
    # A mapping, not a bare path: a task may require the submission to name the
    # surface that changed, and the operation that changed it is what knows.
    return {"candidate": {"path": staged, "changed_surface": part.role.value,
                          # The platform's own monitor refuses an identical
                          # payload resubmitted, so saying it here lets the
                          # framework decline a submission it would refuse --
                          # and keeps "ran out of new ideas" off the record as
                          # an anti-cheat trip, which is a different fact.
                          "repeats_earlier": not fresh},
            "mutation": {"stage": "mutate", "part": part.name, "file": target,
                         "bytes": len(proposed.encode("utf-8")),
                         "digest": mark, "model_calls": calls,
                         "asked_again_to_differ": len(attempts) > 1,
                         # Stated, because a repeat that survives the retry is
                         # what the monitor will refuse, and the record should
                         # say the operation knew.
                         "repeats_an_earlier_candidate": not fresh,
                         "saw_truncated_text": truncated,
                         "used_analysis": bool(analysis),
                         "used_evidence": bool(evidence.get("performed")),
                         "saw_instances": len(evidence.get("per_task") or {})}}


# ----------------------------------------------------- change -> experiment

def novelty(call: Mapping[str, Any]) -> dict[str, Any]:
    """Report whether the candidate repeats a version already recorded.

    What this compares is the candidate's own digest against the digests the
    ledger holds for that part.  It is **exact-match novelty**: a candidate
    differing by one character is novel here.  Saying that plainly is better
    than implying a similarity judgement this does not make.
    """
    declaration, part, source, target = _part(call)
    staged = Path(call["workspace"]) / _candidate_path(call["inputs"]["candidate"])
    path = staged / target if target else staged
    current = digest(path.read_text(encoding="utf-8", errors="replace"))

    # What the monitor compares: this run's own earlier payloads. Comparable by
    # construction, because every entry was computed the same way over the same
    # kind of text.
    staged = already_staged(call)
    # More than once in a list that holds every staging in order: the first
    # entry is this candidate's own, so a second means an earlier round staged
    # the same bytes.
    repeated = staged.count(current) > 1

    # The ledger's part digests are a second, separate comparison, and they are
    # NOT comparable with the above: declaration.scan digests the whole part,
    # this digests the one rewritten file. Reporting them as one comparison is
    # how this operation came to call a candidate novel that the monitor then
    # refused as an identical payload resubmitted.
    ledger_digests = []
    for version in call["ledger"].versions(declaration.object_id):
        for row in getattr(version.manifest, "parts", ()) or ():
            if getattr(row, "name", None) == part.name:
                found = getattr(row, "digest", None)
                if found:
                    ledger_digests.append(found)
    return {"novelty": {"stage": "novelty", "novel": not repeated,
                        "comparison": "exact match against this run's earlier "
                                      "staged candidates",
                        "candidates_compared": max(0, len(staged) - 1),
                        "ledger_part_versions": len(ledger_digests),
                        "ledger_comparable": False,
                        "note": "the ledger's part digests cover the whole part "
                                "and this digest is of the rewritten file, so "
                                "they are counted and not compared",
                        "digest": current}}


def validate(call: Mapping[str, Any]) -> dict[str, Any]:
    """Check the candidate is well-formed before anything is spent on it.

    Non-empty, and -- for a Python or shell target -- that it parses.  A
    candidate that cannot be parsed would otherwise reach the gate and spend a
    billed evaluation to learn that.

    Parsing is a weak check and known to be one: on epfl6 every candidate
    RSIHub submitted parsed, and they measured 1.807714097870419,
    2.063583926554019 and 3.0 against a baseline of 1.5773059818086757, each
    one costing a billed gate attempt to find out.  ``sh -n`` cannot see that.

    With ``options.probe_before_gate`` the check does not stop at the text: the
    candidate is measured once at the run's **unbilled** level and compared
    with the parent's own score from this lap, and one the declared objective
    says is not better is refused before the gate is spent on it.  It is
    configuration and not the default, because refusing on a number is a
    decision about the search and the plain stage does not make it -- and
    because the arm without it is the control the arm with it is measured
    against.

    Declaring it requires ``metric`` and ``objective`` beside it, as
    ``flashrsi.evolve``'s options already do.  Which direction is better is the
    configuration's to state; an operation that assumed it would be wrong on
    half the tasks, and :func:`gate` says the same thing about itself.
    """
    _, _, source, target = _part(call)
    staged = Path(call["workspace"]) / _candidate_path(call["inputs"]["candidate"])
    path = staged / target if target else staged
    text = path.read_text(encoding="utf-8", errors="replace")

    checks: dict[str, Any] = {"non_empty": bool(text.strip())}
    name = target or source.name
    if name.endswith(".py"):
        try:
            compile(text, name, "exec")
            checks["parses"] = True
        except SyntaxError as error:
            checks["parses"] = False
            checks["error"] = f"line {error.lineno}: {error.msg}"
    elif name.endswith(".sh"):
        import shutil as _shutil
        import subprocess
        shell = _shutil.which("sh")
        if shell is None:
            checks["parses"] = None
            checks["error"] = "no shell on the control host to parse with"
        else:
            done = subprocess.run([shell, "-n", str(path)], capture_output=True,
                                  text=True, timeout=30)
            checks["parses"] = done.returncode == 0
            if done.returncode != 0:
                checks["error"] = (done.stderr or done.stdout).strip()[:400]
    ok = bool(checks["non_empty"]) and checks.get("parses") is not False
    validation: dict[str, Any] = {"stage": "validate", "ok": ok, "file": name,
                                  "checks": checks}
    options = call.get("options") or {}
    if ok and options.get("probe_before_gate"):
        probe = _probe_against_parent(
            call, _candidate_path(call["inputs"]["candidate"]), options)
        validation["probe"] = probe
        if probe.get("better") is False:
            validation["ok"] = ok = False
    return {"validation": validation}


def _probe_against_parent(call: Mapping[str, Any], rel: str,
                          options: Mapping[str, Any]) -> dict[str, Any]:
    """Measure the staged candidate unbilled and compare it with the parent.

    The parent's number comes from ``state["parent_metrics"]``, which
    :func:`rollout` leaves there earlier in the same lap.  A lap with no parent
    score, no unbilled level, or no declared direction does not refuse: it says
    which of those it was.  Refusing for a reason it cannot state would be the
    same mistake as staging an empty answer.
    """
    metric = str(options.get("metric") or "")
    objective = str(options.get("objective") or "")
    if not metric or objective not in ("minimize", "maximize"):
        return {"performed": False, "reason":
                "probe_before_gate needs 'metric' and 'objective' (minimize or "
                "maximize) declared beside it: refusing a candidate on a number "
                "means knowing which direction is better, and this operation "
                "does not assume it"}
    level = _unbilled_level(call)
    if level is None:
        return {"performed": False, "reason":
                "this run declared no unbilled invocation level, so the "
                "candidate cannot be measured without billing the gate -- "
                "which is the cost this check exists to avoid"}
    state = call.get("state")
    parent = (state.get("parent_metrics") if isinstance(state, dict) else None) or {}
    reference = parent.get(metric)
    _, part, _, _ = _part(call)
    out = call["evaluate"](path=rel, level=level,
                           changed_surface=part.role.value,
                           rationale="RSIHub validate: unbilled probe before the gate")
    rows = list(out.get("candidates") or ())
    score = ((rows[0].get("metrics") if rows else None) or {}).get(metric)
    row: dict[str, Any] = {"performed": True, "level": level, "metric": metric,
                           "objective": objective, "billed": out.get("billed"),
                           "score": score, "parent_score": reference}
    if not isinstance(score, (int, float)):
        row["better"] = None
        row["reason"] = ("the probe returned no " + metric + ", so there is "
                         "nothing to compare and this check does not refuse")
        return row
    if not isinstance(reference, (int, float)):
        row["better"] = None
        row["reason"] = ("this lap measured no parent score under " + metric +
                         ", so there is nothing to compare it with")
        return row
    row["better"] = (float(score) < float(reference) if objective == "minimize"
                     else float(score) > float(reference))
    return row


# ----------------------------------------------- experiment -> observe

def reflect(call: Mapping[str, Any]) -> dict[str, Any]:
    """Turn the certified result into the next lap's feedback."""
    gate = dict(call["inputs"]["gate"])
    mutation = call["inputs"].get("mutation") or {}
    state = call.get("state")
    parent = state.get("parent_metrics") if isinstance(state, dict) else None
    prompt = ["A change was made and then scored. Say in at most four sentences",
              "what the next attempt should do differently. Be concrete.",
              "", "--- what was changed ---",
              str(mutation.get("file") or mutation.get("part") or "the mutable part"),
              "", "--- what the evaluation returned ---", str(gate.get("result"))]
    if parent:
        prompt += ["", "--- the unchanged part's own score, measured this lap ---",
                   json.dumps(dict(parent), sort_keys=True, ensure_ascii=False)]
    prompt += ["", "--- the platform's verdict ---",
               "accepted" if gate.get("accepted") else "not accepted",
               # Without this sentence the model reads "accepted" as success.
               # It was observed doing exactly that on epfl6: a candidate that
               # scored digit-identical to the parent came back accepted, and
               # the feedback told the next lap to change nothing at all.
               "accepted means the candidate was valid and was scored. It does "
               "not mean the score improved. Compare the numbers above "
               "yourself, and say plainly if they did not move."]
    text = call["model"].complete("\n".join(prompt), max_tokens=600)
    # Left where the next lap's ``analyze`` reads it (see the note there).
    if isinstance(state, dict):
        state["feedback"] = text.strip()
    return {"feedback": {"stage": "reflect", "text": text.strip(),
                         "accepted": bool(gate.get("accepted")),
                         "saw_parent_score": bool(parent),
                         "carried_in_state": isinstance(state, dict)}}


def gate(call: Mapping[str, Any]) -> dict[str, Any]:
    """Keep or discard, by the verdict the platform's own gate returned.

    RSIHub's stage is named ``gate`` and this reads the framework's gate: the
    two are not the same thing, and this one does not re-decide the score.  An
    algorithm comparing raw numbers here would have to know the objective's
    direction, and the platform has already applied it.  What this stage adds
    is the refusals the framework does not make: a repeat, or a candidate that
    failed validation, is not kept even when the number came back acceptable.
    """
    verdict = dict(call["inputs"]["gate"])
    novel = call["inputs"].get("novelty") or {}
    checks = call["inputs"].get("validation") or {}
    accepted = bool(verdict.get("accepted"))
    refusals = []
    if novel and not novel.get("novel", True):
        refusals.append("the candidate repeats a version already recorded")
    if checks and not checks.get("ok", True):
        refusals.append("the candidate failed validation")
    return {"decision": {"stage": "gate", "keep": accepted and not refusals,
                         "accepted_by_platform": accepted,
                         "refusals": refusals}}


def record(call: Mapping[str, Any]) -> dict[str, Any]:
    """Version what this lap produced, and bind the result to that version.

    ``produced_by`` is this step's own id, so "this version came from this step
    of this lap" survives into the ledger instead of being an inference someone
    has to make from the configuration.
    """
    declaration = declaration_of(call)
    roots = call.get("object_roots") or {}
    root = roots.get(declaration.object_id)
    if root is None:
        raise StageRefused(
            f"the run bound no root for {declaration.object_id!r}, so there is "
            "nothing to scan into a version")
    verdict = dict(call["inputs"]["gate"])
    decision = call["inputs"].get("decision") or {}

    version = call["ledger"].commit_boundary(
        declaration, root, produced_by=str(call["step"]),
        note="RSIHub record: " + ("keep" if decision.get("keep") else "discard"),
        missing_ok=True)

    result = verdict.get("result")
    value, metric = None, "gate"
    if isinstance(result, Mapping):
        metric = str(result.get("metric") or result.get("id") or "gate")
        for key in ("value", "score", "metric_value"):
            if isinstance(result.get(key), (int, float)):
                value = float(result[key])
                break
        if value is None:
            metrics = result.get("metrics")
            if isinstance(metrics, Mapping):
                for name, found in metrics.items():
                    if isinstance(found, (int, float)):
                        value, metric = float(found), str(name)
                        break
    if value is not None:
        call["record_result"](version.version_id, metric=metric, value=value,
                              step=str(call["step"]), billed=True,
                              detail={"accepted": bool(verdict.get("accepted")),
                                      "stage": "record"})
    return {"verdict": {"stage": "record", "version_id": version.version_id,
                        "keep": bool(decision.get("keep")),
                        "recorded_metric": metric if value is not None else None,
                        "recorded_value": value,
                        # Stated, because a version with no bound result is a
                        # real outcome and not a failure to look.
                        "value_found": value is not None}}


__all__ = ["CANDIDATE_NAME", "PARENT_NAME", "StageRefused", "analyze", "gate",
           "mutate", "novelty", "record", "reflect", "rollout", "select",
           "validate"]
