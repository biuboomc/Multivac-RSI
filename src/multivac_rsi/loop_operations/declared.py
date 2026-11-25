"""The interpreters for operations defined as data: ``prompt``, ``prompt_edit``, ``script``.

A definition (:mod:`multivac_rsi.op_definitions`) is a template and a declared
shape; these two functions are the only code that ever runs for one. A
structure selects them like any registered operation and names the definition
it pins in ``options.definition``::

    {"name": "refine", "plugin": "prompt_edit",
     "inputs": ["candidate"], "outputs": ["candidate", "edit"],
     "options": {"definition": "refine_v1@sha256:...", "file": "run.sh",
                 "part_role": "tool"}}

Both read the definition from the run's own store, which proves its bytes are
its address on every read, and both call the run's ``model`` handle -- the one
``loop_host`` wraps on the run's budget -- so a defined operation spends what
any operation spends and cannot buy itself inference elsewhere.

``prompt`` returns named values a later step reads, parsed as JSON and checked
against the definition's ``output_schema``; a reply that does not match is
refused, not coerced. It cannot produce a candidate.

``prompt_edit`` rewrites **one file of the mutable part** and stages the whole
part as a candidate, exactly as the shipped algorithms do
(:mod:`multivac_rsi.loop_operations.part_edit`). With a ``candidate`` input it
refines that staged candidate; without one, the part as it stands. Whether the
candidate is any good is the framework's gate to decide.

``script`` runs the definition's code in an ``env`` compute lease
(:mod:`multivac_rsi.script_lease`), not here: CPU only, at most 4, offline, with a
copy of the part and its inputs as JSON. Its outputs come back as JSON and are
checked against the definition. A ``candidate`` is ``candidate_text`` -- the
replacement of ``options.file`` -- staged as ``prompt_edit`` stages one. An
evaluation the script wants is an ``evaluate_requests`` entry: the platform
stages each, submits it through the run's broker at ``options.evaluate_level``
(declared and unbilled, or the call is refused before any lease), at most
``max_evaluations`` of them, and runs the script once more with the projected
rows. What a script reports is agent evidence (``evidence_kind:
agent_script``), never a sealed measure.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Mapping

from multivac_rsi.loop_operations.part_edit import (
    PartEditRefused,
    already_staged,
    ask_for_text,
    declaration_of,
    digest,
    full_target_text,
    mutable_part,
    part_path,
    remember_staged,
    last_reply,
    require_text,
    stage_candidate,
    target_inside,
)
from multivac_rsi.op_definitions import OpDefError, OpDefStore, check_output

#: Where the store is, inside the run directory an operation is called with.
STORE = "loop/opdefs"
#: How much of one input's rendering a template receives.
INPUT_CHARS = 6000
STAGED_PREFIX = "prompt_edit"


class DeclaredOpRefused(RuntimeError):
    """A defined operation that cannot run as defined.

    ``recoverable`` says the refusal is about the definition, the options or
    what the script returned -- what *this* lap was given, which the next lap
    can be given differently -- so the lap ends and the run goes on
    (``multivac_rsi.loop_runner.LAP_RECOVERABLE``). It is False for the refusals
    about the run's own wiring: no run directory to read a definition from, no
    compute lease to run a script in, no model to call. No lap can answer those.

    acc13h-1124a (2026-11-24 22:53:32Z) ended with one of its thirty
    submissions on a recoverable one, raised by an operation the layer above had
    declared sixty seconds earlier.
    """

    def __init__(self, message: str, *, recoverable: bool = False) -> None:
        super().__init__(message)
        self.lap_recoverable = bool(recoverable)


def _definition(call: Mapping[str, Any], kind: str) -> tuple[str, dict[str, Any]]:
    options = call.get("options") or {}
    ref = options.get("definition")
    if not isinstance(ref, str) or not ref:
        raise DeclaredOpRefused(f"a {kind} operation names its definition in options.definition", recoverable=True)
    run_dir = call.get("run_dir")
    if run_dir is None:
        raise DeclaredOpRefused("a defined operation reads its definition from the run directory, "
                                "and this call carries none")
    try:
        definition = OpDefStore(Path(run_dir) / STORE).get(ref)
    except OpDefError as error:
        raise DeclaredOpRefused(str(error), recoverable=True) from None
    if definition.get("kind") != kind:
        raise DeclaredOpRefused(f"{ref} is a {definition.get('kind')} definition, and this "
                                f"operation interprets {kind}", recoverable=True)
    return ref, definition


def _rendered(value: Any) -> str:
    if isinstance(value, str):
        text = value
    else:
        try:
            text = json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
        except (TypeError, ValueError):
            text = repr(value)
    return text if len(text) <= INPUT_CHARS else text[:INPUT_CHARS] + "\n[... cut at %d characters]" % INPUT_CHARS


def render(definition: Mapping[str, Any], call: Mapping[str, Any], **known: Any) -> str:
    """The template with its placeholders filled. Unknown ones were refused at definition."""
    options = call.get("options") or {}
    inputs = call.get("inputs") or {}
    values = {"round": call.get("round"), "metric": options.get("metric", ""),
              "objective": options.get("objective", ""), **known}

    def fill(match: re.Match) -> str:
        name = match.group(1).strip()
        if name.startswith("input:"):
            return _rendered(inputs.get(name[len("input:"):]))
        return _rendered(values.get(name, ""))
    return re.sub(r"\{\{\s*([^{}]+?)\s*\}\}", fill, str(definition["template"]))


def _json_reply(text: str) -> Any:
    """The JSON object in a reply, allowing a code fence around it and nothing else."""
    body = (text or "").strip()
    fence = re.match(r"^```[a-zA-Z]*\s*\n(.*)\n```\s*$", body, re.S)
    if fence:
        body = fence.group(1).strip()
    try:
        return json.loads(body)
    except ValueError:
        start, end = body.find("{"), body.rfind("}")
        if start >= 0 and end > start:
            try:
                return json.loads(body[start:end + 1])
            except ValueError:
                pass
    raise DeclaredOpRefused("the model's reply is not JSON, which this definition's output_schema requires", recoverable=True)


def _unbilled(call: Mapping[str, Any], name: Any) -> str:
    """``options.evaluate_level``, if the run performs it and it bills nothing."""
    if not isinstance(name, str) or not name:
        raise DeclaredOpRefused("a script that asks for evaluations names options.evaluate_level, "
                                "an unbilled level this run declared", recoverable=True)
    levels = call.get("levels") or ()
    pairs = dict(levels.items()) if isinstance(levels, Mapping) else {str(item): None for item in levels}
    if name not in pairs:
        raise DeclaredOpRefused(f"evaluate_level {name!r} is not a level this run performs "
                                f"({', '.join(sorted(pairs)) or 'none'})", recoverable=True)
    billed = getattr(getattr(pairs[name], "access", None), "billed", None)
    if billed is True or (billed is None and name == "gate"):
        raise DeclaredOpRefused(f"evaluate_level {name!r} is billed; a script's evaluations are "
                                "performed only at an unbilled level", recoverable=True)
    return name


def _projected(row: Mapping[str, Any]) -> dict[str, Any]:
    """What a script is handed back of one evaluation: the level's metrics, nothing else."""
    out = {"metrics": dict(row.get("metrics") or {})}
    if isinstance(row.get("per_task"), Mapping) and row["per_task"]:
        out["per_task"] = dict(row["per_task"])
    return out


def _script_outputs(ref: str, definition: Mapping[str, Any], value: Mapping[str, Any]) -> dict[str, Any]:
    declared = [name for name in definition["outputs"] if name != "candidate"]
    allowed = {*declared, "evaluate_requests"} | ({"candidate_text"} if "candidate" in definition["outputs"]
                                                  else set())
    unknown = sorted(set(value) - allowed)
    if unknown:
        raise DeclaredOpRefused(f"{ref}: the script returned {', '.join(unknown)}, which its definition "
                                "does not declare", recoverable=True)
    schema = definition.get("output_schema")
    if schema:
        try:
            check_output(definition, {key: value[key] for key in value if key in declared})
        except OpDefError as error:
            raise DeclaredOpRefused(f"{ref}: {error}", recoverable=True) from None
    return dict(value)


def script(call: Mapping[str, Any]) -> dict[str, Any]:
    """Run a script definition in its own CPU lease and hand back its checked outputs."""
    from multivac_rsi.script_lease import ScriptLeaseError
    ref, definition = _definition(call, "script")
    options = call.get("options") or {}
    leases = call.get("script_leases")
    if leases is None or not hasattr(leases, "session"):
        raise DeclaredOpRefused("a script operation runs in a compute lease, and this run has no "
                                "script leases (no compute, or no image); it is never run in the "
                                "controller")
    wants_evaluations = int(definition.get("max_evaluations") or 0) > 0
    level = _unbilled(call, options.get("evaluate_level")) if wants_evaluations else None
    try:
        declaration = declaration_of(call)
        wanted = str(options.get("part_role") or "").strip() or None
        part = mutable_part(declaration, flashrsi_role_wanted=wanted)
        source = part_path(call, declaration, part)
        target = (target_inside(call, source)
                  if "candidate" in definition["outputs"] or wants_evaluations else None)
        base, origin = _staged_base(call, source, target or "")
    except PartEditRefused as error:
        raise DeclaredOpRefused(str(error), recoverable=getattr(error, 'lap_recoverable', False)) from None
    inputs = call.get("inputs") or {}
    given = {"round": call.get("round"), "metric": options.get("metric", ""),
             "objective": options.get("objective", ""),
             "inputs": {name: inputs.get(name) for name in definition["inputs"]}}
    meta: dict[str, Any] = {"definition": ref, "evidence_kind": "agent_script", "from": origin,
                            "level": level, "evaluations": 0, "evaluate_requests_dropped": 0,
                            "billed": False}
    staged_paths: list[str] = []
    try:
        with leases.session(ref, definition, round_=call.get("round"), step=call.get("step")) as session:
            session.stage(base)
            value = _script_outputs(ref, definition, session.run(given))
            requests = value.pop("evaluate_requests", None)
            if requests:
                if not wants_evaluations:
                    raise DeclaredOpRefused(f"{ref} asked for evaluations and declares "
                                            "max_evaluations 0", recoverable=True)
                if not isinstance(requests, list) or not all(
                        isinstance(item, Mapping) and isinstance(item.get("text"), str) for item in requests):
                    raise DeclaredOpRefused(f"{ref}: evaluate_requests is a list of "
                                            "{text, note} objects", recoverable=True)
                cap = int(definition["max_evaluations"])
                kept, meta["evaluate_requests_dropped"] = requests[:cap], max(0, len(requests) - cap)
                evaluations = []
                for number, item in enumerate(kept, 1):
                    name = "script-%s-r%d-e%d" % (definition["name"], int(call.get("round") or 0), number)
                    staged = stage_candidate(call, base, target or "", require_text(item["text"], name), name)
                    staged_paths.append(staged)
                    out = call["evaluate"](path=staged, level=level, changed_surface=part.role.value,
                                           rationale=f"script {definition['name']}: evaluation "
                                                     f"{number} it asked for"
                                                     + (f" ({str(item.get('note'))[:200]})"
                                                        if item.get("note") else ""))
                    if out.get("billed"):
                        meta["billed"] = True
                    rows = list(out.get("candidates") or ())
                    evaluations.append({"note": str(item.get("note") or "")[:200],
                                        **_projected(rows[0] if rows else {})})
                meta["evaluations"] = len(evaluations)
                value = _script_outputs(ref, definition, session.run({**given, "evaluations": evaluations}))
                if value.pop("evaluate_requests", None):
                    meta["evaluate_requests_dropped"] += 1
            missing = [name for name in definition["outputs"]
                       if name != "candidate" and name not in value]
            if missing:
                raise DeclaredOpRefused(f"{ref}: the script returned no {', '.join(missing)}, which its "
                                        "definition declares", recoverable=True)
            if "candidate" in definition["outputs"] and not isinstance(value.get("candidate_text"), str):
                raise DeclaredOpRefused(f"{ref}: the script returned no candidate_text, the replacement "
                                        f"of {target}", recoverable=True)
            meta["phases"] = session.phase
            meta["lease_id"] = session.lease
    except ScriptLeaseError as error:
        raise DeclaredOpRefused(f"{ref}: {error}", recoverable=True) from None
    out: dict[str, Any] = {name: value[name] for name in definition["outputs"] if name != "candidate"}
    if "candidate" in definition["outputs"]:
        proposed = require_text(value["candidate_text"], f"{ref} candidate_text")
        mark = digest(proposed)
        fresh = remember_staged(call, mark)
        name = "script-%s-r%d" % (definition["name"], int(call.get("round") or 0))
        out["candidate"] = {"path": stage_candidate(call, base, target, proposed, name),
                            "changed_surface": part.role.value, "repeats_earlier": not fresh,
                            "digest": mark}
    meta["evaluated_paths"] = staged_paths
    out["script_meta"] = meta
    return out


def prompt(call: Mapping[str, Any]) -> dict[str, Any]:
    """Render, ask the run's model once, and return the schema-checked fields."""
    ref, definition = _definition(call, "prompt")
    model = call.get("model")
    if model is None or not hasattr(model, "complete"):
        raise DeclaredOpRefused("a prompt operation calls the run's model, and this run has none")
    text = model.complete(render(definition, call), max_tokens=int(definition["max_tokens"]))
    try:
        reply = check_output(definition, _json_reply(str(text or "")))
    except OpDefError as error:
        raise DeclaredOpRefused(f"{ref}: {error}", recoverable=True) from None
    out = {name: reply[name] for name in definition["outputs"]}
    out["prompt_meta"] = {"definition": ref, "chars": len(str(text or ""))}
    return out


def _staged_base(call: Mapping[str, Any], source: Path, target: str) -> tuple[Path, str]:
    """Where the text to rewrite comes from: the input candidate, or the part."""
    candidate = (call.get("inputs") or {}).get("candidate")
    rel = candidate.get("path") if isinstance(candidate, Mapping) else candidate
    if isinstance(rel, str) and rel.strip():
        workspace = Path(call["workspace"]).resolve()
        staged = (workspace / rel).resolve()
        if staged != workspace and workspace not in staged.parents:
            raise DeclaredOpRefused("the input candidate names a path outside the workspace", recoverable=True)
        if staged.exists():
            return staged, "candidate:" + rel
    return source, "part"


def prompt_edit(call: Mapping[str, Any]) -> dict[str, Any]:
    """Rewrite one file of the mutable part as the definition asks, and stage it."""
    ref, definition = _definition(call, "prompt_edit")
    options = call.get("options") or {}
    try:
        declaration = declaration_of(call)
        wanted = str(options.get("part_role") or "").strip() or None
        part = mutable_part(declaration, flashrsi_role_wanted=wanted)
        source = part_path(call, declaration, part)
        target = target_inside(call, source)
        base, origin = _staged_base(call, source, target)
        current = full_target_text(call, base, target)
    except PartEditRefused as error:
        raise DeclaredOpRefused(str(error), recoverable=getattr(error, 'lap_recoverable', False)) from None
    what = "the replacement of " + (target or part.name)
    asked = render(definition, call, file_text=current, file_name=target or part.name)
    proposed, calls = ask_for_text(call["model"], [asked], max_tokens=int(definition["max_tokens"]),
                                   what=what)
    seen = set(already_staged(call))
    again = False
    if (proposed or "").strip() and digest(proposed) in seen:
        proposed, more = ask_for_text(
            call["model"], [asked, "", "--- already submitted in an earlier round of this run, so "
                                       "do not return it again ---", proposed[:2000]],
            max_tokens=int(definition["max_tokens"]), what=what)
        calls += more
        again = True
    proposed = require_text(proposed, what, reply=last_reply(call["model"]))
    mark = digest(proposed)
    fresh = remember_staged(call, mark)
    name = "%s-%s-r%d" % (STAGED_PREFIX, definition["name"], int(call.get("round") or 0))
    staged = stage_candidate(call, base, target, proposed, name)
    out = {"candidate": {"path": staged, "changed_surface": part.role.value,
                         "repeats_earlier": not fresh, "digest": mark},
           "edit": {"definition": ref, "part": part.name, "file": target, "from": origin,
                    "digest": mark, "bytes": len(proposed.encode("utf-8")), "model_calls": calls,
                    "asked_again_to_differ": again, "repeats_an_earlier_candidate": not fresh}}
    return {key: value for key, value in out.items()
            if key == "candidate" or key in definition["outputs"]}


__all__ = ["DeclaredOpRefused", "prompt", "prompt_edit", "render", "script"]
