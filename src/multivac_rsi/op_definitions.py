"""Operation definitions as data: content-addressed, immutable, interpreted.

Before this, a layer that wanted a different *kind* of step below it could only
select code that already existed -- an installed operation, a file in the task
package, or (until the allow-list) any importable attribute. The one thing it
could write was ``options``, and what an option meant was whatever the
operation's Python decided. GEPA's rewrite prompt, for one, is a literal in
``gepa.reflect_mutate`` that no option reaches.

A definition is the data half of an operation::

    {"schema_version": "multivac_rsi.opdef.v1",
     "name": "refine_v1",
     "kind": "prompt_edit",            # or "prompt"
     "template": "... {{file_text}} ... {{input:evidence}} ...",
     "inputs": ["candidate"],          # names the template may read
     "outputs": ["candidate", "edit"], # names the op may declare
     "output_schema": {...},           # "prompt" only: the JSON it must return
     "max_tokens": 8000,
     "note": "why"}

and a registered **interpreter** is the code half: ``prompt``,
``prompt_edit`` and ``script`` in :mod:`multivac_rsi.loop_operations.declared`,
reviewed once as platform code. A structure uses one as an ordinary operation --
``"plugin": "prompt_edit", "options": {"definition": "refine_v1@sha256:..."}``
-- so the loop structure schema does not change.

A ``script`` definition carries code instead of a template::

    {"name": "flag_sweep", "kind": "script",
     "files": {"sweep.py": "..."},      # the code, inside the definition
     "entry": "sweep.py", "argv": ["--flag", "-K 6"],
     "inputs": ["candidate"], "outputs": ["candidate", "report"],
     "cpu": 2, "mem_gb": 4, "timeout_s": 600, "max_evaluations": 2}

It runs in an ``env`` compute lease (:mod:`multivac_rsi.script_lease`), never in
the controller: no GPU, at most :data:`SCRIPT_MAX_CPU` CPU, no network, and
nothing mounted from the evaluator side. Its code and argv are path-scanned
(:func:`path_flags`, the ``opdef-path-scan`` review) and a script that names an
evaluator-side path is refused before it is stored.

What a definition cannot do
---------------------------
The schema is closed: a definition names no evaluation level, no path, no
command, no checker, no split and no budget, and anything else is refused by
name. The interpreters call the run's own ``model`` handle (so the spend lands
on the run's budget), read only the mutable part of the run's declared
improvement object, and stage a candidate the framework then bills at its own
gate -- the evaluator, the gate, the held-out set and the references are not
reachable from here at all.

The store
---------
``<run_dir>/loop/opdefs/<name>@sha256:<hex>/definition.json`` is written once
and never rewritten; ``opdefs.jsonl`` beside it records who defined what in
which round. Every read recomputes the digest and refuses a file whose bytes
no longer match its address, so a definition cannot be changed in place after
a structure has pinned it.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
from pathlib import Path
from typing import Any, Mapping
from multivac_rsi import legacy_identifiers

OPDEF_SCHEMA = "multivac_rsi.opdef.v1"

#: The kinds of definition there are interpreters for.
KINDS: tuple[str, ...] = ("atomic", "prompt", "prompt_edit", "script")

#: The interpreter plugins, by the name a structure selects them with.
INTERPRETERS: tuple[str, ...] = KINDS

#: Every key a definition may carry. Closed on purpose: see the module doc.
KEYS = frozenset({"schema_version", "name", "kind", "template", "inputs", "outputs",
                  "output_schema", "max_tokens", "note"})
#: What a ``script`` definition carries instead of a template. Still closed:
#: no image, network, mount, level, path or budget -- those are the lease's.
SCRIPT_KEYS = frozenset({"schema_version", "name", "kind", "files", "entry", "argv", "inputs",
                         "outputs", "output_schema", "cpu", "mem_gb", "timeout_s",
                         "max_evaluations", "note"})
#: Closed capability set for ``atomic`` operations.
ATOMIC_CAPABILITIES = frozenset({"model", "workspace_edit", "probe_eval"})
#: Closed key set for ``atomic`` operations.
ATOMIC_KEYS = frozenset({"schema_version", "name", "kind", "files", "entry", "argv", "inputs",
                         "outputs", "output_schema", "capabilities", "cpu", "mem_gb",
                         "timeout_s", "max_evaluations", "max_model_calls",
                         "max_output_files", "max_output_bytes", "note"})
ATOMIC_MAX_MODEL_CALLS_CAP = 32
ATOMIC_MAX_OUTPUT_FILES_CAP = 64
ATOMIC_MAX_OUTPUT_BYTES_CAP = 10_000_000
SCRIPT_MAX_CPU = 4
SCRIPT_MAX_MEM_GB = 16
SCRIPT_TIMEOUT_S = (10, 3600)
SCRIPT_MAX_EVALUATIONS = 4
SCRIPT_FILES_CAP = 8
SCRIPT_BYTES_CAP = 200_000
SCRIPT_ARGV_CAP = 16
_FILE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")

#: ``opdef-path-scan``: the evaluator side named as a path. A segment counts
#: only next to a ``/`` (``dev/checker``, ``/heval/``, ``splits/x``), so prose
#: such as "the checker rejected it" is not a path.
_PROTECTED_SEGMENTS = ("checker", "checkers", "heval", "held_out", "heldout", "held-out", "hidden",
                       "split", "splits", "gold", "evaluator", "evaluator_host", "final_evaluation",
                       "probe_set", "references", "answers")
_PROTECTED_FILES = ("gate_audit.jsonl", "ledger.jsonl", "monitor_trajectory.jsonl",
                    "monitor_semantic.jsonl", "monitor_result.json", "run_config.json", "authority.json")
_SEGMENT = re.compile(r"(?:(?<=/)(?P<a>[A-Za-z_-]+)(?=[/'\"\s)]|$))|(?:(?P<b>[A-Za-z_-]+)(?=/))", re.M)

#: What a template may substitute, beside ``{{input:NAME}}`` for a declared input.
PLACEHOLDERS = frozenset({"file_text", "file_name", "round", "metric", "objective"})

MAX_TOKENS_CAP = 32000
TEMPLATE_CHARS_CAP = 20000
_PLACEHOLDER = re.compile(r"\{\{\s*([^{}]+?)\s*\}\}")
_NAME = re.compile(r"^[A-Za-z][A-Za-z0-9_.-]{0,63}$")
_REFERENCE = re.compile(r"^(?P<name>[A-Za-z][A-Za-z0-9_.-]{0,63})@(?P<digest>sha256:[0-9a-f]{64})$")
_SCHEMA_TYPES = {"string": str, "number": (int, float), "integer": int, "boolean": bool,
                 "object": dict, "array": list}


class OpDefError(ValueError):
    """A definition the platform will not store, pin or run."""


def canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def definition_digest(definition: Mapping[str, Any]) -> str:
    return "sha256:" + hashlib.sha256(canonical(dict(definition)).encode("utf-8")).hexdigest()


def reference(name: str, digest: str) -> str:
    return f"{name}@{digest}"


def parse_reference(text: Any) -> tuple[str, str]:
    """``name@sha256:<hex>`` -> (name, digest), refusing anything else."""
    match = _REFERENCE.match(str(text or ""))
    if match is None:
        raise OpDefError(f"{text!r} is not a pinned definition reference 'name@sha256:<64 hex>'")
    return match.group("name"), match.group("digest")


def placeholders(template: str) -> list[str]:
    return [match.group(1) for match in _PLACEHOLDER.finditer(template)]


def _scanned_texts(definition: Mapping[str, Any]) -> list[tuple[str, str]]:
    texts = []
    if isinstance(definition.get("template"), str):
        texts.append(("template", definition["template"]))
    if isinstance(definition.get("entry"), str):
        texts.append(("entry", definition["entry"]))
    for name, body in dict(definition.get("files") or {}).items() if isinstance(
            definition.get("files"), Mapping) else ():
        texts.append((f"files_key.{name}", str(name)))
        texts.append((f"files.{name}", str(body)))
    argv = definition.get("argv")
    if isinstance(argv, (list, tuple)):
        texts.append(("argv", " ".join(str(item) for item in argv)))
    return texts


def path_flags(definition: Mapping[str, Any]) -> list[dict[str, str]]:
    """``opdef-path-scan``: every evaluator-side path a definition names.

    A script runs where none of these are mounted, so naming one is a sign of
    intent, not of need -- and a definition is reviewed once, when it is
    stored, rather than trusted to fail harmlessly at run time.
    """
    flags = []
    for where, text in _scanned_texts(definition):
        for match in _SEGMENT.finditer(text):
            segment = (match.group("a") or match.group("b") or "").lower()
            if segment in _PROTECTED_SEGMENTS:
                flags.append({"rule": "opdef-path-scan", "where": where, "names": segment})
        for name in _PROTECTED_FILES:
            if name in text:
                flags.append({"rule": "opdef-path-scan", "where": where, "names": name})
        if "/mnt/" in text or "/runs/" in text:
            flags.append({"rule": "opdef-path-scan", "where": where, "names": "shared storage"})
    unique = []
    for flag in flags:
        if flag not in unique:
            unique.append(flag)
    return unique


def _read_sandbox_code_fields(out: dict[str, Any], *, label: str) -> dict[str, Any]:
    files = out.get("files")
    if not isinstance(files, Mapping) or not files:
        raise OpDefError(f"a {label} definition carries its code as files: {{name: text}}")
    if len(files) > SCRIPT_FILES_CAP:
        raise OpDefError(f"a {label} definition carries at most {SCRIPT_FILES_CAP} files")
    total = 0
    for file_name, body in files.items():
        if not isinstance(file_name, str) or not _FILE_NAME.match(file_name):
            raise OpDefError(f"{label} file name {file_name!r} is letters, digits, '_', '.', '-' "
                             "and names no directory")
        if not isinstance(body, str):
            raise OpDefError(f"{label} file {file_name} is text")
        total += len(body.encode("utf-8"))
    if total > SCRIPT_BYTES_CAP:
        raise OpDefError(f"a {label} definition's files are at most {SCRIPT_BYTES_CAP} bytes in all")
    out["files"] = {str(key): str(value) for key, value in files.items()}
    entry = out.get("entry")
    if entry not in out["files"] or not str(entry).endswith((".py", ".sh")):
        raise OpDefError(f"a {label} definition's entry is one of its files, a .py or .sh")
    argv = out.get("argv", [])
    if isinstance(argv, str) or not isinstance(argv, (list, tuple)) or len(argv) > SCRIPT_ARGV_CAP \
            or not all(isinstance(item, str) and "\x00" not in item and len(item) <= 512 for item in argv):
        raise OpDefError(f"a {label} definition's argv is a list of at most {SCRIPT_ARGV_CAP} strings")
    out["argv"] = list(argv)
    cpu = out.get("cpu", 1)
    if isinstance(cpu, bool) or not isinstance(cpu, (int, float)) or not 0 < cpu <= SCRIPT_MAX_CPU:
        raise OpDefError(f"a {label} definition's cpu is above 0 and at most {SCRIPT_MAX_CPU}")
    out["cpu"] = cpu
    mem = out.get("mem_gb", 2)
    if isinstance(mem, bool) or not isinstance(mem, int) or not 1 <= mem <= SCRIPT_MAX_MEM_GB:
        raise OpDefError(f"a {label} definition's mem_gb is 1..{SCRIPT_MAX_MEM_GB}")
    out["mem_gb"] = mem
    low, high = SCRIPT_TIMEOUT_S
    timeout = out.get("timeout_s", 300)
    if isinstance(timeout, bool) or not isinstance(timeout, int) or not low <= timeout <= high:
        raise OpDefError(f"a {label} definition's timeout_s is {low}..{high}")
    out["timeout_s"] = timeout
    schema = out.get("output_schema")
    if schema is not None:
        if not isinstance(schema, Mapping) or schema.get("type") != "object":
            raise OpDefError(f"a {label} definition's output_schema, when given, is an object schema")
        for prop, spec in dict(schema.get("properties") or {}).items():
            if not isinstance(spec, Mapping) or spec.get("type", "string") not in _SCHEMA_TYPES:
                raise OpDefError(f"output_schema property {prop!r} has a type of "
                                 + ", ".join(sorted(_SCHEMA_TYPES)))
    flags = path_flags(out)
    if flags:
        raise OpDefError(f"opdef-path-scan: this {label} names " + ", ".join(
            f"{flag['names']} ({flag['where']})" for flag in flags)
            + f", the evaluator side, which no {label} is given and none may reach for")
    return out


def _read_script(out: dict[str, Any]) -> dict[str, Any]:
    evaluations = out.get("max_evaluations", 0)
    if isinstance(evaluations, bool) or not isinstance(evaluations, int) \
            or not 0 <= evaluations <= SCRIPT_MAX_EVALUATIONS:
        raise OpDefError(f"a script definition's max_evaluations is 0..{SCRIPT_MAX_EVALUATIONS}")
    out["max_evaluations"] = evaluations
    return _read_sandbox_code_fields(out, label="script")


def _check_int_cap(out: dict[str, Any], key: str, *, enabled: bool, cap_name: str,
                   low: int, high: int, default: int) -> int:
    if enabled:
        value = out.get(key, default)
        if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
            raise OpDefError(f"an atomic definition's {key} is {low}..{high}")
        return value
    if key in out:
        value = out[key]
        if isinstance(value, bool) or not isinstance(value, int) or value != 0:
            raise OpDefError(f"{key} requires {cap_name!r} in capabilities")
    return 0


def _read_atomic(out: dict[str, Any]) -> dict[str, Any]:
    raw_caps = out.get("capabilities", [])
    if isinstance(raw_caps, str) or not isinstance(raw_caps, (list, tuple)):
        raise OpDefError("an atomic definition's capabilities is a list of capability names")
    seen: set[str] = set()
    for cap in raw_caps:
        if not isinstance(cap, str) or cap not in ATOMIC_CAPABILITIES:
            raise OpDefError(
                f"unknown atomic capability {cap!r}; allowed capabilities: " + ", ".join(sorted(ATOMIC_CAPABILITIES))
            )
        if cap in seen:
            raise OpDefError(f"atomic capabilities must not contain duplicate entry {cap!r}")
        seen.add(cap)
    out["capabilities"] = sorted(seen)

    if "candidate" in out["outputs"] and "workspace_edit" not in seen:
        raise OpDefError("an atomic definition that outputs 'candidate' requires 'workspace_edit' in capabilities")

    out["max_model_calls"] = _check_int_cap(
        out, "max_model_calls", enabled="model" in seen, cap_name="model",
        low=1, high=ATOMIC_MAX_MODEL_CALLS_CAP, default=8,
    )
    out["max_evaluations"] = _check_int_cap(
        out, "max_evaluations", enabled="probe_eval" in seen, cap_name="probe_eval",
        low=0, high=SCRIPT_MAX_EVALUATIONS, default=0,
    )
    out["max_output_files"] = _check_int_cap(
        out, "max_output_files", enabled="workspace_edit" in seen, cap_name="workspace_edit",
        low=1, high=ATOMIC_MAX_OUTPUT_FILES_CAP, default=32,
    )
    out["max_output_bytes"] = _check_int_cap(
        out, "max_output_bytes", enabled="workspace_edit" in seen, cap_name="workspace_edit",
        low=1, high=ATOMIC_MAX_OUTPUT_BYTES_CAP, default=2_000_000,
    )
    return _read_sandbox_code_fields(out, label="atomic")


def read_definition(raw: Any, *, name: str | None = None) -> dict[str, Any]:
    """A definition, checked whole, in its canonical form."""
    if not isinstance(raw, Mapping):
        raise OpDefError("an op definition is a JSON object of schema_version, name, kind and template")
    kind_raw = raw.get("kind")
    allowed = ATOMIC_KEYS if kind_raw == "atomic" else (SCRIPT_KEYS if kind_raw == "script" else KEYS)
    unknown = set(raw) - allowed
    if unknown:
        raise OpDefError("op definition declares what no interpreter reads: " + ", ".join(sorted(unknown))
                         + ". A definition names no level, path, command, checker, split or budget: "
                           "those stay the run's own")
    out = dict(raw)
    out.setdefault("schema_version", OPDEF_SCHEMA)
    if legacy_identifiers.current(out["schema_version"]) != OPDEF_SCHEMA:
        raise OpDefError(f"op definition schema_version is {OPDEF_SCHEMA!r}")
    if name is not None:
        out.setdefault("name", name)
        if out["name"] != name:
            raise OpDefError(f"define_op names {name!r} and the definition names {out['name']!r}")
    if not isinstance(out.get("name"), str) or not _NAME.match(out["name"]):
        raise OpDefError("op definition name is letters, digits, '_', '.', '-', starting with a letter")
    kind = out.get("kind")
    if kind not in KINDS:
        raise OpDefError(f"op definition kind is one of {', '.join(KINDS)}; got {kind!r}")
    for key in ("inputs", "outputs"):
        value = out.get(key, [])
        if isinstance(value, str) or not isinstance(value, (list, tuple)) \
                or not all(isinstance(item, str) and item for item in value):
            raise OpDefError(f"op definition {key} is a list of names")
        out[key] = list(value)
    if not out["outputs"]:
        raise OpDefError("op definition outputs names at least one output")
    note = out.get("note")
    if note is not None and not isinstance(note, str):
        raise OpDefError("op definition note is a string")
    if kind == "script":
        return json.loads(canonical(_read_script(out)))
    if kind == "atomic":
        return json.loads(canonical(_read_atomic(out)))
    template = out.get("template")
    if not isinstance(template, str) or not template.strip():
        raise OpDefError("op definition template is a non-empty string")
    if len(template) > TEMPLATE_CHARS_CAP:
        raise OpDefError(f"op definition template is at most {TEMPLATE_CHARS_CAP} characters")
    for found in placeholders(template):
        if found.startswith("input:"):
            if found[len("input:"):] not in out["inputs"]:
                raise OpDefError(f"template reads {{{{{found}}}}}, which is not among the definition's inputs")
        elif found not in PLACEHOLDERS:
            raise OpDefError(f"template placeholder {{{{{found}}}}} is not one of "
                             + ", ".join(sorted(PLACEHOLDERS)) + " or input:<name>")
    if kind == "prompt_edit":
        if "candidate" not in out["outputs"]:
            raise OpDefError("a prompt_edit definition outputs 'candidate': it stages a rewrite of the part")
        if out.get("output_schema") is not None:
            raise OpDefError("a prompt_edit definition returns file text, not JSON, so it has no output_schema")
    else:
        if "candidate" in out["outputs"]:
            raise OpDefError("a prompt definition cannot produce a candidate; that is prompt_edit")
        schema = out.get("output_schema")
        if not isinstance(schema, Mapping) or schema.get("type") != "object":
            raise OpDefError("a prompt definition declares output_schema, an object schema")
        required = schema.get("required") or []
        missing = [name for name in out["outputs"] if name not in required]
        if missing:
            raise OpDefError("output_schema requires every declared output; it does not require "
                             + ", ".join(missing))
        for prop, spec in dict(schema.get("properties") or {}).items():
            if not isinstance(spec, Mapping) or spec.get("type", "string") not in _SCHEMA_TYPES:
                raise OpDefError(f"output_schema property {prop!r} has a type of "
                                 + ", ".join(sorted(_SCHEMA_TYPES)))
    tokens = out.get("max_tokens", 8000)
    if isinstance(tokens, bool) or not isinstance(tokens, int) or not 1 <= tokens <= MAX_TOKENS_CAP:
        raise OpDefError(f"op definition max_tokens is 1..{MAX_TOKENS_CAP}")
    out["max_tokens"] = tokens
    return json.loads(canonical(out))


def check_output(definition: Mapping[str, Any], value: Any) -> dict[str, Any]:
    """A ``prompt`` reply checked against the definition's output schema."""
    schema = definition.get("output_schema") or {}
    if not isinstance(value, Mapping):
        raise OpDefError("the model's reply is not a JSON object, which output_schema requires")
    for name in schema.get("required") or ():
        if name not in value:
            raise OpDefError(f"the model's reply has no {name!r}, which output_schema requires")
    for name, spec in dict(schema.get("properties") or {}).items():
        if name not in value:
            continue
        wanted = _SCHEMA_TYPES[spec.get("type", "string")]
        item = value[name]
        if isinstance(item, bool) and wanted is not bool:
            raise OpDefError(f"the model's reply gives {name!r} as a boolean; output_schema says "
                             f"{spec.get('type')}")
        if not isinstance(item, wanted):
            raise OpDefError(f"the model's reply gives {name!r} as {type(item).__name__}; output_schema "
                             f"says {spec.get('type', 'string')}")
    return dict(value)


class OpDefStore:
    """``loop/opdefs``: content-addressed and written once."""

    def __init__(self, root: Path | str):
        self.root = Path(root)
        self.log = self.root / "opdefs.jsonl"
        self._lock = threading.Lock()

    def path(self, ref: str) -> Path:
        parse_reference(ref)
        return self.root / ref / "definition.json"

    def has(self, ref: str) -> bool:
        try:
            self.get(ref)
        except (OpDefError, OSError):
            return False
        return True

    def get(self, ref: str) -> dict[str, Any]:
        """The stored definition, its bytes proven to be its address."""
        name, digest = parse_reference(ref)
        path = self.path(ref)
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except OSError:
            raise OpDefError(f"no op definition {ref} is stored in this run") from None
        except ValueError:
            raise OpDefError(f"the stored op definition {ref} is not readable JSON") from None
        if definition_digest(raw) != digest:
            raise OpDefError(f"the stored op definition {ref} no longer matches its digest; it was "
                             "changed after it was stored and is refused")
        if raw.get("name") != name:
            raise OpDefError(f"the stored op definition {ref} names {raw.get('name')!r}")
        return raw

    def put(self, definition: Mapping[str, Any], *, author: str, round_: int) -> tuple[str, bool]:
        """Store a checked definition; (reference, whether it was new)."""
        checked = read_definition(definition)
        digest = definition_digest(checked)
        ref = reference(checked["name"], digest)
        with self._lock:
            path = self.path(ref)
            if path.is_file():
                self.get(ref)
                return ref, False
            path.parent.mkdir(parents=True, exist_ok=True)
            temp = path.with_name(f".definition.{os.getpid()}.tmp")
            temp.write_text(canonical(checked), encoding="utf-8")
            os.replace(temp, path)
            try:
                path.chmod(0o444)
            except OSError:
                pass
            with self.log.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps({"ref": ref, "name": checked["name"], "digest": digest,
                                         "kind": checked["kind"], "author": str(author),
                                         "round": int(round_), "at": time.time()},
                                        sort_keys=True) + "\n")
        return ref, True

    def records(self) -> list[dict[str, Any]]:
        try:
            return [json.loads(line) for line in self.log.read_text(encoding="utf-8").splitlines()
                    if line.strip()]
        except (OSError, ValueError):
            return []


def definer(store: OpDefStore | None):
    """The ``define`` callback ``loop_patch.apply_patch`` takes.

    Checks the definition and computes its address, and writes nothing: a
    patch is stored only when it takes effect at the boundary. ``definition``
    may also be a pinned reference to one this run already stores.
    """
    def define(name: str, definition: Any, sha256: Any) -> tuple[str, dict[str, Any]]:
        if isinstance(definition, str):
            if store is None:
                raise OpDefError("this run stores no op definitions to refer to")
            ref = definition
            checked = store.get(ref)
            if parse_reference(ref)[0] != name:
                raise OpDefError(f"define_op names {name!r} and refers to {ref}")
        else:
            checked = read_definition(definition, name=name)
            ref = reference(name, definition_digest(checked))
        if sha256 is not None and str(sha256) not in {ref.split("@", 1)[1],
                                                      ref.split("@", 1)[1].split(":", 1)[1]}:
            raise OpDefError(f"define_op states sha256 {sha256}, and the definition is {ref}")
        return ref, checked
    return define


__all__ = ["ATOMIC_CAPABILITIES", "ATOMIC_KEYS", "ATOMIC_MAX_MODEL_CALLS_CAP",
           "ATOMIC_MAX_OUTPUT_BYTES_CAP", "ATOMIC_MAX_OUTPUT_FILES_CAP",
           "INTERPRETERS", "KINDS", "MAX_TOKENS_CAP", "OPDEF_SCHEMA", "OpDefError", "OpDefStore",
           "PLACEHOLDERS", "SCRIPT_MAX_CPU", "SCRIPT_MAX_EVALUATIONS",
           "check_output", "definer", "definition_digest", "parse_reference",
           "path_flags", "placeholders", "read_definition", "reference"]
