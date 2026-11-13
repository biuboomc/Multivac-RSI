"""The interpreters for operations defined as data: ``prompt`` and ``prompt_edit``.

A definition (:mod:`rsiplat.op_definitions`) is a template and a declared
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
(:mod:`rsiplat.loop_operations.part_edit`). With a ``candidate`` input it
refines that staged candidate; without one, the part as it stands. Whether the
candidate is any good is the framework's gate to decide.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Mapping

from rsiplat.loop_operations.part_edit import (
    PartEditRefused,
    already_staged,
    ask_for_text,
    declaration_of,
    digest,
    full_target_text,
    mutable_part,
    part_path,
    remember_staged,
    require_text,
    stage_candidate,
    target_inside,
)
from rsiplat.op_definitions import OpDefError, OpDefStore, check_output

#: Where the store is, inside the run directory an operation is called with.
STORE = "loop/opdefs"
#: How much of one input's rendering a template receives.
INPUT_CHARS = 6000
STAGED_PREFIX = "prompt_edit"


class DeclaredOpRefused(RuntimeError):
    """A defined operation that cannot run as defined."""


def _definition(call: Mapping[str, Any], kind: str) -> tuple[str, dict[str, Any]]:
    options = call.get("options") or {}
    ref = options.get("definition")
    if not isinstance(ref, str) or not ref:
        raise DeclaredOpRefused(f"a {kind} operation names its definition in options.definition")
    run_dir = call.get("run_dir")
    if run_dir is None:
        raise DeclaredOpRefused("a defined operation reads its definition from the run directory, "
                                "and this call carries none")
    try:
        definition = OpDefStore(Path(run_dir) / STORE).get(ref)
    except OpDefError as error:
        raise DeclaredOpRefused(str(error)) from None
    if definition.get("kind") != kind:
        raise DeclaredOpRefused(f"{ref} is a {definition.get('kind')} definition, and this "
                                f"operation interprets {kind}")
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
    raise DeclaredOpRefused("the model's reply is not JSON, which this definition's output_schema requires")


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
        raise DeclaredOpRefused(f"{ref}: {error}") from None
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
            raise DeclaredOpRefused("the input candidate names a path outside the workspace")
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
        raise DeclaredOpRefused(str(error)) from None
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
    proposed = require_text(proposed, what)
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


__all__ = ["DeclaredOpRefused", "prompt", "prompt_edit", "render"]
