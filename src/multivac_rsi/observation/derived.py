"""Derived channels: observation channels the Agent defines for itself.

A task package declares what its roles perceive (:mod:`.channels`). A run's
Agent may add to that, for itself or -- from a layer above -- for the Agent of a
strictly lower layer, a **derived channel**: a script that reads some of the
sources the receiving Agent may already see and writes what that Agent should
look at instead (a table read off the spectra, a cropped or annotated image).
The definition is data::

    {"schema_version": "multivac_rsi.observation_channel.v1",
     "id": "peak_table",                    # a new id, not a package channel or source
     "modality": "text",                    # or "image"
     "description": "what the files are",
     "inputs": ["dev_spectra"],             # source ids in the receiver's visible set
     "transform": {"files": {"main.py": "..."}, "entry": "main.py", "argv": [],
                   "cpu": 1, "mem_gb": 2, "timeout_s": 300},
     "budget": {"max_files": 16, "max_bytes_per_file": 65536,
                "model_calls": 0, "max_output_tokens": 2048},
     "layer": 0,                            # optional: which layer's Agent receives it
     "note": "why"}

It travels as the one op of a loop patch, ``{"op": "define_channel", "channel":
{...}}`` (``multivac_rsi.loop_patch.v1``), whose ``base_version`` is the receiving
run's observation-plan digest. The run's own Agent sends it with ``multivac-rsi
observation define``; a layer above sends it with ``multivac-rsi layer commit-patch``.
Both reach :meth:`DerivedChannels.install`, which is the one place it is
checked:

* **Inputs** must be in the receiver's ``outer_agent`` visible set and be
  workspace files; anything else is refused with the reason, and the refusal
  is journaled (``observation_channel_refused``).
* **Layer.** A layer's patch may name only a strictly lower layer; a run's own
  Agent only itself.
* **Review.** The script is an ``multivac_rsi.opdef.v1`` definition of kind
  ``script``: closed keys (no network, image, mount or GPU field exists),
  CPU <= 4, the evaluator-side path scan (``opdef-path-scan``). It is stored
  content-addressed in ``loop/opdefs`` and journaled as ``loop_op_reviewed``,
  the review every script op gets.
* **Versioning.** A new or changed definition is a new plan version under
  ``control/observation/`` (``versions.jsonl`` and ``vNNNN.json``), with a new
  plan digest; ``control/observation.json`` is rewritten with it.

Then the transform runs (:meth:`DerivedChannels.materialize`): an ``env``
script lease (``multivac_rsi.script_lease``) -- no GPU, CPU from the definition, the
run's network policy for that role, which must be ``none`` -- that is given the
definition's files and a copy of the input sources' files and nothing else.
When it declares ``model_calls``, a phase may return ``model_requests``; the
Host sends them through the run's own metered driver client (the driver bound
and the run's token budget), and the next phase receives the replies. The lease
itself never reaches the network. The output is files (``items``) that are
indexed with :func:`index_observations` against the run's sealed digests and
hidden sources; a hit refuses the whole output (``observation_output_refused``).
What passes is delivered to the receiving Agent's workspace under
``observations/<id>/`` with ``observations/index.json`` beside it, and carries
its provenance: ``transform``, ``definition_sha256``, ``input_sha256``, the
lease, and the model calls and tokens charged to the run.

Inner-model observation is not edited here: a definition for ``inner_model``
is refused.
"""
from __future__ import annotations

import base64
import binascii
import contextlib
import hashlib
import json
import os
import re
import shutil
import threading
import time
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Mapping

from multivac_rsi.observation.channels import MAX_IMAGE_BYTES, SCHEMA
from multivac_rsi.observation.delivery import (INDEX_SCHEMA, TEXT_EXTENSIONS, TEXT_MEDIA_TYPE, WORKSPACE_FILE, _matches,
                                          _walk, index_observations)
from multivac_rsi.observation.errors import ObservationError
from multivac_rsi.observation.plan import RECORD_PATH, ObservationPlan, run_record
from multivac_rsi.observation.roles import INNER_MODEL, OUTER_AGENT, ROLES
from multivac_rsi.observation.sealing import refuse_sealed, sha256_file
from multivac_rsi.observation.sources import EXTENSIONS, ID, MEDIA_TYPES, WORKSPACE_FILES, sniff_image_bytes
from multivac_rsi.observation.transforms import AGENT_SCRIPT, PROVENANCE_FIELDS
from multivac_rsi import gate_ops, legacy_identifiers

CHANNEL_SCHEMA = "multivac_rsi.observation_channel.v1"
VERSIONS_SCHEMA = "multivac_rsi.observation_versions.v1"
STATUS_SCHEMA = "multivac_rsi.observation_status.v1"
#: Host-side home of the plan versions and every transform run.
ROOT = "control/observation"
#: Where a derived channel's files reach the receiving Agent: its workspace.
DELIVERY_ROOT = "observations"
DELIVERED_INDEX = DELIVERY_ROOT + "/index.json"
DERIVED_MODALITIES = ("text", "image")
MAX_INPUTS = 8
MAX_FILES = 64
MAX_TEXT_BYTES = 256 << 10
#: A transform's output travels back as one JSON file of at most this size
#: (``script_lease.OUTPUT_BYTES_CAP``), so no budget may promise more.
MAX_TOTAL_BYTES = 900_000
MAX_MODEL_CALLS = 16
MAX_CALL_OUTPUT_TOKENS = 8192
DESCRIPTION_CHARS = 2000

_FIELDS = {"schema_version", "id", "role", "modality", "description", "inputs", "transform", "budget", "layer",
           "note"}
_TRANSFORM_FIELDS = {"files", "entry", "argv", "cpu", "mem_gb", "timeout_s"}
_BUDGET_FIELDS = {"max_files", "max_bytes_per_file", "max_total_bytes", "model_calls", "max_output_tokens"}
_REQUEST_FIELDS = {"messages", "system", "max_tokens"}
_ITEM_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
#: The shape an Agent fills in, as ``multivac-rsi observation status`` shows it.
TEMPLATE = {"schema_version": CHANNEL_SCHEMA, "id": "<a new lower-case id>", "modality": " or ".join(DERIVED_MODALITIES),
            "description": "<what the files are>", "inputs": ["<a visible source id>"],
            "transform": {"files": {"main.py": "<code>"}, "entry": "main.py", "argv": [], "cpu": 1, "mem_gb": 2,
                          "timeout_s": 300},
            "budget": {"max_files": 16, "max_bytes_per_file": 65536, "model_calls": 0, "max_output_tokens": 2048},
            "note": "<why>"}
PROTOCOL = ("The entry runs as `python3 main.py --inputs IN.json --part /job/part --out OUT.json` (sh for a .sh "
            "entry), with no network. IN.json holds inputs: [{source, path, sha256}] (read-only files under "
            "/job/part), responses (null, or the replies to your model_requests: [{text, tokens}]) and "
            "model_calls_left. Write OUT.json as {\"items\": [{\"name\": \"x.txt\", \"text\": \"...\"}]} (an "
            "image channel: {\"name\": \"x.png\", \"base64\": \"...\"}); with budget.model_calls > 0 a phase may "
            "instead write {\"model_requests\": [{\"messages\": [...], \"system\": \"...\", \"max_tokens\": N}]} "
            "and is run again with the replies, which the platform gets through the run's metered driver and "
            "charges to the run's budget.")


class DerivedChannelError(ObservationError):
    """A channel definition, patch or output that is refused, with a code.

    Codes: ``invalid`` (malformed), ``conflict`` (written against another plan
    version), ``not_visible`` (an input outside the visible set),
    ``not_allowed`` (the wrong layer), ``review`` (the path scan),
    ``unsupported`` (an inner-model channel), ``network`` (the env role is not
    offline), ``budget`` (more model calls than declared), ``sealed`` (the
    output holds sealed material), ``not_configured`` and ``failed``.
    """

    def __init__(self, message: str, code: str = "invalid"):
        super().__init__(message)
        self.code = code


def canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_of(value: Any) -> str:
    return "sha256:" + hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def _int(raw, name, low, high, default):
    value = raw.get(name, default)
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        raise DerivedChannelError("budget.%s is an integer from %d to %d" % (name, low, high))
    return value


def _budget(raw, modality) -> dict:
    if not isinstance(raw, Mapping) or set(raw) - _BUDGET_FIELDS:
        raise DerivedChannelError("budget is {" + ", ".join(sorted(_BUDGET_FIELDS)) + "}")
    per_ceiling = MAX_TEXT_BYTES if modality == "text" else min(MAX_IMAGE_BYTES, MAX_TOTAL_BYTES)
    files = _int(raw, "max_files", 1, MAX_FILES, 16)
    per = _int(raw, "max_bytes_per_file", 1, per_ceiling, min(per_ceiling, 65536 if modality == "text" else 524288))
    total = _int(raw, "max_total_bytes", 1, MAX_TOTAL_BYTES, min(MAX_TOTAL_BYTES, files * per))
    return {"max_files": files, "max_bytes_per_file": per, "max_total_bytes": total,
            "model_calls": _int(raw, "model_calls", 0, MAX_MODEL_CALLS, 0),
            "max_output_tokens": _int(raw, "max_output_tokens", 1, MAX_CALL_OUTPUT_TOKENS, 2048)}


def read_channel_definition(raw: Any, *, taken=()) -> tuple[dict, dict]:
    """A derived channel's definition, checked whole: ``(definition, script opdef)``.

    ``taken`` holds the ids a derived channel may not take (the package's
    channels and sources). Raises :class:`DerivedChannelError`.
    """
    from multivac_rsi.op_definitions import OPDEF_SCHEMA, OpDefError, read_definition
    if not isinstance(raw, Mapping):
        raise DerivedChannelError("define_channel carries the channel definition as an object")
    unknown = set(raw) - _FIELDS
    if unknown:
        raise DerivedChannelError("a channel definition declares what nothing reads: " + ", ".join(sorted(unknown))
                                  + "; it holds " + ", ".join(sorted(_FIELDS)))
    if legacy_identifiers.current(raw.get("schema_version", CHANNEL_SCHEMA)) != CHANNEL_SCHEMA:
        raise DerivedChannelError("a channel definition has schema_version " + CHANNEL_SCHEMA)
    cid = raw.get("id")
    if not isinstance(cid, str) or not ID.fullmatch(cid):
        raise DerivedChannelError("a channel id is lower-case letters, digits and '_', starting with a letter")
    if cid in set(taken):
        raise DerivedChannelError("channel id %s is a channel or source the task package declares; a derived "
                                  "channel takes a new id" % cid)
    role = raw.get("role", OUTER_AGENT)
    if role == INNER_MODEL:
        raise DerivedChannelError("a derived channel is for the outer Agent; what the model under test observes "
                                  "is not edited by a channel definition in this version", "unsupported")
    if role not in ROLES:
        raise DerivedChannelError("role is one of " + ", ".join(ROLES))
    modality = raw.get("modality")
    if modality not in DERIVED_MODALITIES:
        raise DerivedChannelError("a derived channel's modality is one of " + ", ".join(DERIVED_MODALITIES))
    inputs = raw.get("inputs")
    if (not isinstance(inputs, list) or not 1 <= len(inputs) <= MAX_INPUTS or len(set(map(str, inputs))) != len(inputs)
            or any(not isinstance(item, str) or not ID.fullmatch(item) for item in inputs)):
        raise DerivedChannelError("inputs lists 1 to %d distinct source ids" % MAX_INPUTS)
    description = raw.get("description", "")
    note = raw.get("note")
    if not isinstance(description, str) or len(description) > DESCRIPTION_CHARS:
        raise DerivedChannelError("description is a string of at most %d characters" % DESCRIPTION_CHARS)
    if note is not None and not isinstance(note, str):
        raise DerivedChannelError("note is a string")
    transform = raw.get("transform")
    if not isinstance(transform, Mapping):
        raise DerivedChannelError("transform is {files, entry, argv?, cpu?, mem_gb?, timeout_s?}")
    extra = set(transform) - _TRANSFORM_FIELDS
    if extra:
        raise DerivedChannelError("transform declares " + ", ".join(sorted(extra)) + ": a transform says what it "
                                  "runs, not where -- its lease has no network, no GPU, no image or mount choice, "
                                  "and it is given only its input sources")
    script = {"schema_version": OPDEF_SCHEMA, "name": "observe." + cid, "kind": "script", **dict(transform),
              "inputs": list(inputs), "outputs": ["items"], "max_evaluations": 0}
    if note:
        script["note"] = note[:1000]
    try:
        script = read_definition(script)
    except OpDefError as error:
        code = "review" if "opdef-path-scan" in str(error) else "invalid"
        raise DerivedChannelError("transform: " + str(error), code) from None
    out = {"schema_version": CHANNEL_SCHEMA, "id": cid, "role": role, "modality": modality,
           "description": description, "inputs": list(inputs),
           "transform": {key: script[key] for key in ("files", "entry", "argv", "cpu", "mem_gb", "timeout_s")},
           "budget": _budget(raw.get("budget") or {}, modality)}
    if note:
        out["note"] = note
    if "layer" in raw:
        layer = raw["layer"]
        if isinstance(layer, bool) or not isinstance(layer, int) or layer < 0:
            raise DerivedChannelError("layer is a layer index, 0 or more")
        out["layer"] = layer
    return out, script


def channel_record(definition: Mapping, *, ref: str, script_ref: str) -> dict:
    """The plan's channel entry for a derived channel, in the shape :func:`index_observations` reads."""
    budget = definition["budget"]
    out = {"id": definition["id"], "role": OUTER_AGENT, "modality": definition["modality"],
           "delivery": WORKSPACE_FILE, "description": definition["description"],
           "paths": ["%s/%s/*" % (DELIVERY_ROOT, definition["id"])],
           "history": {"keep_last": 0, "max_keep_last": 0}, "required": True,
           "max_total_bytes": budget["max_total_bytes"],
           "transform": {"plugin": AGENT_SCRIPT, "options": {}, "definition": ref, "script": script_ref,
                         "inputs": list(definition["inputs"]), "model_calls": budget["model_calls"]}}
    if definition["modality"] == "text":
        out.update(media_types=[TEXT_MEDIA_TYPE], max_files=budget["max_files"],
                   max_bytes_per_file=budget["max_bytes_per_file"])
    else:
        out.update(media_types=list(MEDIA_TYPES), max_images=budget["max_files"],
                   max_bytes_per_image=budget["max_bytes_per_file"])
    return out


def _reply_text(result: Mapping, protocol: str) -> str:
    if protocol == "messages":
        return "".join(str(block.get("text") or "") for block in result.get("content") or ()
                       if isinstance(block, Mapping) and block.get("type") == "text")
    if protocol == "responses":
        return "".join(str(block.get("text") or "") for item in result.get("output") or ()
                       if isinstance(item, Mapping) and item.get("type") == "message"
                       for block in item.get("content") or ()
                       if isinstance(block, Mapping) and block.get("type") == "output_text")
    choices = result.get("choices") or []
    message = (choices[0].get("message") if choices and isinstance(choices[0], Mapping) else None) or {}
    content = message.get("content") if isinstance(message, Mapping) else None
    return content if isinstance(content, str) else ""


class DerivedChannels:
    """One run's derived channels: their versions, their transforms and their delivery.

    ``plan`` is the run's resolved plan (package channels only); ``stage`` the
    Agent stage the input sources were staged in; ``workspace`` the Host path
    of the receiving Agent's workspace, where outputs are delivered (None:
    kept Host-side only). ``scripts`` is the run's ``ScriptLeases``;
    ``model_session`` a callable returning a context manager that yields the
    run's metered driver client (``driver_transport.configured_model_client``);
    ``layer_index`` this run's index in a layer stack, None outside one.
    """

    def __init__(self, *, run_dir, plan: ObservationPlan, stage, workspace=None, sealed=frozenset(),
                 hidden=None, scripts=None, opdefs=None, model_session: Callable | None = None,
                 journal=None, layer_index: int | None = None, asynchronous: bool = True):
        from multivac_rsi.op_definitions import OpDefStore
        if not plan.declared:
            raise DerivedChannelError("this run has no observation plan to derive channels from", "not_configured")
        self.run_dir = Path(run_dir)
        self.root = self.run_dir / ROOT
        derived = plan.derived_channels(OUTER_AGENT)
        self.base_plan = plan.with_derived([]) if derived else plan
        self.stage = Path(stage)
        self.workspace = Path(workspace) if workspace is not None else None
        self.sealed = frozenset(sealed)
        self.hidden = list(self.base_plan.hidden_workspace_sources(OUTER_AGENT) if hidden is None else hidden)
        self.scripts = scripts
        self.opdefs = opdefs if opdefs is not None else OpDefStore(self.run_dir / "loop/opdefs")
        self.model_session = model_session
        self.journal = journal
        self.layer_index = layer_index
        self.asynchronous = asynchronous
        self._lock = threading.RLock()
        self._threads: list[threading.Thread] = []
        self._ensure_initial()

    # ------------------------------------------------------------ versions
    def _versions_path(self) -> Path:
        return self.root / "versions.jsonl"

    def records(self) -> list[dict]:
        try:
            text = self._versions_path().read_text(encoding="utf-8")
        except OSError:
            return []
        return [json.loads(line) for line in text.splitlines() if line.strip()]

    def current(self) -> dict:
        return self.records()[-1]

    def _version_file(self, version: str) -> Path:
        return self.root / (version + ".json")

    def channels(self, version: str | None = None) -> dict:
        version = version or self.current()["version"]
        return json.loads(self._version_file(version).read_text(encoding="utf-8"))["channels"]

    def plan(self, version: str | None = None) -> ObservationPlan:
        return self.base_plan.with_derived([entry["channel"] for entry in self.channels(version).values()])

    def _ensure_initial(self) -> None:
        if self.records():
            return
        self._write_version("v0000", {}, parent=None, digest=self.base_plan.digest, author="config", round_=0,
                            kind="launch", note="the run configuration's plan", changed=[])

    def _write_version(self, version, channels, *, parent, digest, author, round_, kind, note, changed) -> dict:
        self.root.mkdir(parents=True, exist_ok=True)
        body = {"schema_version": VERSIONS_SCHEMA, "version": version, "digest": digest, "channels": channels}
        temp = self._version_file(version).with_suffix(".tmp")
        temp.write_text(json.dumps(body, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(temp, self._version_file(version))
        row = {"version": version, "parent": parent, "digest": digest, "author": author, "round": round_,
               "kind": kind, "note": note, "changed": list(changed),
               "channels": {cid: entry["ref"] for cid, entry in channels.items()}, "at": time.time()}
        with self._versions_path().open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, sort_keys=True) + "\n")
        return row

    def _rewrite_record(self, plan: ObservationPlan, row: Mapping) -> None:
        """``control/observation.json`` says the plan in force and its version."""
        path = self.run_dir / RECORD_PATH
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            record = run_record(plan, {})
        record.update(digest=plan.digest, plan=plan.resolved, version=row["version"],
                      launch_digest=self.records()[0]["digest"],
                      derived=sorted(row["channels"]))
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(temp, path)

    def _journal(self, event: str, **fields) -> None:
        if self.journal is not None:
            self.journal.append(event, **fields)

    # ------------------------------------------------------------ install
    def _refuse(self, error: DerivedChannelError, *, author, round_, channel=None, op_index=None):
        self._journal("observation_channel_refused", author=author, round=round_, channel=channel,
                      op_index=op_index, code=error.code, reason=str(error)[:600])
        raise error

    def _taken(self) -> set:
        resolved = self.base_plan.resolved
        ids = {c["id"] for role in ROLES for c in self.base_plan.channels(role)}
        return ids | {source["id"] for source in resolved.get("sources") or ()}

    def _check_layer(self, definition: Mapping, author_layer: int | None) -> None:
        here = self.layer_index or 0
        target = definition.get("layer")
        if author_layer is None:
            if target is not None and target != here:
                raise DerivedChannelError(
                    "this Agent is layer %d and defines channels for itself only; layer %d's channels are "
                    "defined from the layer above it (`multivac-rsi layer commit-patch`)" % (here, target), "not_allowed")
            return
        target = here if target is None else target
        if target >= author_layer:
            raise DerivedChannelError("L%d may define channels only for a strictly lower layer; this patch names "
                                      "layer %d" % (author_layer, target), "not_allowed")
        if target != here:
            raise DerivedChannelError("this patch reached layer %d and names layer %d; a channel is installed by "
                                      "the layer it is for" % (here, target), "not_allowed")

    def _check_inputs(self, definition: Mapping) -> None:
        visible = self.base_plan.visible(OUTER_AGENT)
        outside = [name for name in definition["inputs"] if name not in visible]
        if outside:
            raise DerivedChannelError(
                "channel %s reads %s, outside the outer_agent visible set (%s); a derived channel reads only "
                "what its Agent may already see" % (definition["id"], ", ".join(outside),
                                                     ", ".join(visible) or "empty"), "not_visible")
        sources = self.base_plan.sources
        for name in definition["inputs"]:
            origin = (sources.get(name) or {}).get("origin")
            if origin != WORKSPACE_FILES:
                raise DerivedChannelError("channel %s reads %s, a %s source; a transform reads workspace files"
                                          % (definition["id"], name, origin), "invalid")

    def install(self, patch: Mapping, *, author: str, author_layer: int | None = None, round_: Any = None,
                note: str = "") -> dict:
        """Check a ``define_channel`` patch and make it the next plan version.

        All or nothing: one refused op refuses the patch. Returns the version
        record; the transforms of new or changed channels run next
        (:meth:`materialize`), in the background unless ``asynchronous`` is off.
        """
        from multivac_rsi.loop_patch import LoopPatchError, is_channel_patch, read_patch
        try:
            patch = read_patch(dict(patch or {}))
            if not is_channel_patch(patch):
                raise LoopPatchError("this path installs define_channel ops only; a loop structure is edited "
                                     "through its own patch")
        except LoopPatchError as error:
            self._refuse(DerivedChannelError(error.describe(), error.code), author=author, round_=round_,
                         op_index=error.op_index)
        with self._lock:
            current = self.current()
            if patch["base_version"] != current["digest"]:
                self._refuse(DerivedChannelError(
                    "this patch was written against %s, and the observation plan here is %s (%s); nothing was "
                    "changed. Read the digest with `multivac-rsi observation status` (or `multivac-rsi layer status` from "
                    "above) and write it again" % (patch["base_version"], current["digest"], current["version"]),
                    "conflict"), author=author, round_=round_)
            channels = dict(self.channels(current["version"]))
            changed, seen = [], set()
            for index, op in enumerate(patch["ops"]):
                cid = op["channel"].get("id") if isinstance(op.get("channel"), Mapping) else None
                try:
                    definition, script = read_channel_definition(op.get("channel"), taken=self._taken())
                    if definition["id"] in seen:
                        raise DerivedChannelError("this patch defines %s twice" % definition["id"])
                    seen.add(definition["id"])
                    self._check_layer(definition, author_layer)
                    self._check_inputs(definition)
                except DerivedChannelError as error:
                    self._refuse(error, author=author, round_=round_, channel=cid, op_index=index)
                ref = "%s@%s" % (definition["id"], sha256_of(definition))
                if (channels.get(definition["id"]) or {}).get("ref") == ref:
                    continue
                changed.append((definition, script, ref))
            if not changed:
                return {"version": current["version"], "digest": current["digest"], "unchanged": True,
                        "channels": sorted(channels)}
            for definition, script, ref in changed:
                from multivac_rsi.op_definitions import path_flags
                script_ref, _new = self.opdefs.put(script, author=author, round_=int(round_ or 0))
                self._journal("loop_op_reviewed", round=round_, ref=script_ref, kind="observation_transform",
                              rule="opdef-path-scan", flags=path_flags(script), author=author,
                              channel=definition["id"])
                channels[definition["id"]] = {
                    "ref": ref, "definition": definition, "script": script_ref, "author": author,
                    "round": round_, "channel": channel_record(definition, ref=ref, script_ref=script_ref)}
            plan = self.base_plan.with_derived([entry["channel"] for entry in channels.values()])
            records = self.records()
            version = "v%04d" % len(records)
            ids = [definition["id"] for definition, _script, _ref in changed]
            row = self._write_version(version, channels, parent=current["version"], digest=plan.digest,
                                      author=author, round_=round_, kind="define_channel",
                                      note=str(note or patch.get("note") or "")[:4000], changed=ids)
            self._rewrite_record(plan, row)
            for definition, _script, ref in changed:
                self._journal("observation_channel_defined", round=round_, channel=definition["id"], ref=ref,
                              definition_sha256=ref.split("@", 1)[1], script=channels[definition["id"]]["script"],
                              modality=definition["modality"], inputs=",".join(definition["inputs"]),
                              model_calls=definition["budget"]["model_calls"], author=author, version=version)
            self._journal("observation_plan_versioned", round=round_, version=version, parent=current["version"],
                          digest=plan.digest, author=author, changed=",".join(ids))
            for cid in ids:
                self._state(cid, version, "pending")
        self._schedule(ids, version)
        return {"version": version, "digest": plan.digest, "base_version": current["digest"], "channels": ids,
                "state": "pending", "delivered_to": DELIVERED_INDEX}

    def _schedule(self, ids, version) -> None:
        def work():
            for cid in ids:
                self.materialize(cid, version)
        if not self.asynchronous:
            work()
            return
        thread = threading.Thread(target=work, name="observation-transform-" + version, daemon=True)
        self._threads.append(thread)
        thread.start()

    def wait(self, timeout_s: float | None = None) -> None:
        for thread in list(self._threads):
            thread.join(timeout_s)

    # ------------------------------------------------------------ states
    def _state_path(self) -> Path:
        return self.root / "states.json"

    def states(self) -> dict:
        try:
            return json.loads(self._state_path().read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}

    def _state(self, cid, version, state, **fields) -> None:
        with self._lock:
            states = self.states()
            states[cid] = {"version": version, "state": state, "at": time.time(), **fields}
            self.root.mkdir(parents=True, exist_ok=True)
            temp = self._state_path().with_suffix(".tmp")
            temp.write_text(json.dumps(states, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            os.replace(temp, self._state_path())

    # ------------------------------------------------------------ transform
    def _inputs(self, definition, part: Path) -> list:
        """Copy the input sources' staged files into ``part``; their manifest."""
        stage = self.stage.resolve(strict=True)
        files = list(_walk(stage))
        manifest = []
        for name in definition["inputs"]:
            patterns = list(self.base_plan.sources[name]["paths"])
            for path, rel in files:
                if not _matches(rel, patterns):
                    continue
                if path.is_symlink() or not path.is_file():
                    raise DerivedChannelError("input %s: %s is not a regular file" % (name, rel))
                target = part / name / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, target)
                manifest.append({"source": name, "path": "%s/%s" % (name, rel), "sha256": sha256_file(path)})
        refuse_sealed([(part / row["path"], row["path"]) for row in manifest], self.sealed,
                      holder="a derived channel's input")
        if not manifest:
            raise DerivedChannelError("the input sources %s hold no staged file" % ", ".join(definition["inputs"]))
        return manifest

    def _call_model(self, client, request, definition, charged) -> dict:
        from multivac_rsi.driver_requests import openai_usage_tokens
        if client is None:
            raise DerivedChannelError("this run binds no metered driver client for a transform", "not_configured")
        if not isinstance(request, Mapping) or set(request) - _REQUEST_FIELDS:
            raise DerivedChannelError("a model request is {messages, system?, max_tokens?}")
        messages = request.get("messages")
        if not isinstance(messages, list) or not messages or not all(isinstance(m, Mapping) for m in messages):
            raise DerivedChannelError("a model request carries a non-empty list of messages")
        system = request.get("system")
        if system is not None and not isinstance(system, str):
            raise DerivedChannelError("a model request's system is a string")
        cap = definition["budget"]["max_output_tokens"]
        limit = request.get("max_tokens", cap)
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= cap:
            raise DerivedChannelError("a model request's max_tokens is 1..%d (budget.max_output_tokens)" % cap,
                                      "budget")
        spec = client.spec
        protocol = spec.api_protocol
        if protocol == "messages":
            payload = {"model": spec.model, "messages": list(messages), spec.output_limit_parameter: limit}
            if system:
                payload["system"] = system
        elif protocol == "chat_completions":
            head = [{"role": "system", "content": system}] if system else []
            payload = {"model": spec.model, "messages": head + list(messages), spec.output_limit_parameter: limit}
        else:
            payload = {"model": spec.model, "input": ([{"role": "system", "content": system}] if system else [])
                       + list(messages), spec.output_limit_parameter: limit}
        result = client.request_json(spec.operation, payload)
        tokens = openai_usage_tokens(result, protocol=protocol)
        charged["model_calls"] += 1
        charged["tokens"] += tokens
        return {"text": _reply_text(result, protocol), "tokens": tokens}

    def _check_offline(self) -> None:
        policy = getattr(self.scripts, "policy", None)
        network = getattr(policy, "network", None)
        value = getattr(network, "value", network)
        if value != "none":
            raise DerivedChannelError("a transform runs only in an env lease with no network, and this run's env "
                                      "role allows %s" % (value or "an unstated network"), "network")

    def _write_items(self, definition, value, stage: Path) -> list:
        items = value.get("items") if isinstance(value, Mapping) else None
        budget = definition["budget"]
        if not isinstance(items, list) or not items:
            raise DerivedChannelError("the transform's last phase returns items: a non-empty list of files")
        if len(items) > budget["max_files"]:
            raise DerivedChannelError("the transform returned %d files, over budget.max_files %d"
                                      % (len(items), budget["max_files"]))
        directory = stage / DELIVERY_ROOT / definition["id"]
        directory.mkdir(parents=True)
        names = set()
        for item in items:
            if not isinstance(item, Mapping) or set(item) - {"name", "text", "base64"}:
                raise DerivedChannelError("an output item is {name, text} or {name, base64}")
            name = item.get("name")
            if not isinstance(name, str) or not _ITEM_NAME.match(name) or name in names:
                raise DerivedChannelError("an output item's name is a distinct file name (letters, digits, '_', "
                                          "'.', '-')")
            names.add(name)
            suffix = PurePosixPath(name).suffix.lower()
            if definition["modality"] == "text":
                if not isinstance(item.get("text"), str) or "base64" in item:
                    raise DerivedChannelError("a text channel's item carries text")
                if suffix not in TEXT_EXTENSIONS:
                    raise DerivedChannelError("a text item is named " + ", ".join(TEXT_EXTENSIONS))
                data = item["text"].encode("utf-8")
            else:
                try:
                    data = base64.b64decode(str(item.get("base64") or ""), validate=True)
                except (binascii.Error, ValueError):
                    raise DerivedChannelError("an image item carries base64 image bytes") from None
                facts = sniff_image_bytes(data)
                if suffix not in EXTENSIONS.get(facts["media_type"], ()):
                    raise DerivedChannelError("image item %s is %s; name it %s"
                                              % (name, facts["media_type"], EXTENSIONS[facts["media_type"]][0]))
            (directory / name).write_bytes(data)
        return [(path, rel) for path, rel in _walk(stage)]

    def materialize(self, cid: str, version: str) -> dict:
        """Run channel ``cid`` of plan ``version`` and deliver what passes. Never raises."""
        entry = self.channels(version)[cid]
        definition = entry["definition"]
        out_root = self.root / "derived" / version / cid
        charged = {"model_calls": 0, "tokens": 0}
        lease_id = None
        try:
            if out_root.exists():
                shutil.rmtree(out_root)
            out_root.mkdir(parents=True)
            if self.scripts is None:
                raise DerivedChannelError("this run has no script leases (no compute for an env lease)",
                                          "not_configured")
            self._check_offline()
            script = self.opdefs.get(entry["script"])
            manifest = self._inputs(definition, out_root / "part")
            input_sha256 = sha256_of([[row["source"], row["path"], row["sha256"]] for row in manifest])
            calls = definition["budget"]["model_calls"]
            with contextlib.ExitStack() as stack:
                client = None
                if calls:
                    if self.model_session is None:
                        raise DerivedChannelError("this channel declares model_calls and the run binds no metered "
                                                  "driver client", "not_configured")
                    client = stack.enter_context(self.model_session())
                session = stack.enter_context(self.scripts.session(entry["script"], script, round_=entry.get("round"),
                                                                   step="observation/" + cid))
                lease_id = session.lease
                session.stage(out_root / "part")
                responses = None
                for _phase in range(calls + 1):
                    value = session.run({"channel": cid, "modality": definition["modality"],
                                         "inputs": [dict(row, path="/job/part/" + row["path"]) for row in manifest],
                                         "responses": responses,
                                         "model_calls_left": calls - charged["model_calls"]})
                    requests = value.get("model_requests")
                    if requests is None:
                        break
                    if not isinstance(requests, list) or not requests:
                        raise DerivedChannelError("model_requests is a non-empty list")
                    if len(requests) > calls - charged["model_calls"]:
                        raise DerivedChannelError(
                            "the transform asked for %d model calls with %d left of its declared model_calls %d"
                            % (len(requests), calls - charged["model_calls"], calls), "budget")
                    responses = [self._call_model(client, request, definition, charged) for request in requests]
                else:
                    raise DerivedChannelError("the transform still asks for model calls after its last allowed one",
                                              "budget")
            stage = out_root / "stage"
            files = self._write_items(definition, value, stage)
            try:
                refuse_sealed(files, self.sealed, holder="derived channel %s's output" % cid)
            except ObservationError as error:
                raise DerivedChannelError(str(error), "sealed") from None
            provenance = {"transform": AGENT_SCRIPT, "definition_sha256": entry["ref"].split("@", 1)[1],
                          "input_sha256": input_sha256, "script": entry["script"], "version": version,
                          "author": entry["author"], "lease_id": lease_id, "inputs": manifest,
                          "budget_charge": dict(charged)}
            channel = dict(entry["channel"], provenance={key: provenance[key] for key in
                                                         (*PROVENANCE_FIELDS, "version", "author")})
            index = index_observations(stage, {"schema_version": SCHEMA, "channels": [channel]},
                                       sealed=self.sealed, hidden=self.hidden)
        except DerivedChannelError as error:
            return self._failed(cid, version, error.code, str(error), charged, lease_id)
        except ObservationError as error:
            code = "sealed" if "sealed material" in str(error) else "invalid"
            return self._failed(cid, version, code, str(error), charged, lease_id)
        except Exception as error:  # noqa: BLE001 - a transform's failure is recorded, never raised into the run
            return self._failed(cid, version, "failed", "%s: %s" % (type(error).__name__, error), charged, lease_id)
        provenance["outputs"] = [{"path": row["path"], "sha256": row["sha256"]}
                                 for row in index["images"] + index.get("texts", [])]
        (out_root / "provenance.json").write_text(json.dumps(provenance, indent=2, sort_keys=True) + "\n",
                                                  encoding="utf-8")
        with self._lock:
            if self.current()["version"] != version and self.channels().get(cid, {}).get("ref") != entry["ref"]:
                # A newer definition replaced this one while it ran; its own run delivers.
                self._state(cid, version, "superseded")
                return {"channel": cid, "version": version, "state": "superseded"}
            self._deliver(cid, stage, index)
            self._state(cid, version, "delivered", files=len(provenance["outputs"]),
                        input_sha256=input_sha256, budget_charge=dict(charged), lease_id=lease_id)
        self._journal("observation_channel_delivered", round=entry.get("round"), channel=cid, version=version,
                      files=len(provenance["outputs"]), definition_sha256=provenance["definition_sha256"],
                      input_sha256=input_sha256, lease_id=lease_id, model_calls=charged["model_calls"],
                      tokens=charged["tokens"], index=DELIVERED_INDEX)
        return {"channel": cid, "version": version, "state": "delivered", "provenance": provenance}

    def _failed(self, cid, version, code, reason, charged, lease_id) -> dict:
        state = "refused" if code in {"sealed", "network", "budget", "invalid", "review"} else "failed"
        self._state(cid, version, state, code=code, reason=reason[:600], budget_charge=dict(charged),
                    lease_id=lease_id)
        self._journal("observation_output_refused" if state == "refused" else "observation_channel_failed",
                      channel=cid, version=version, code=code, reason=reason[:600],
                      model_calls=charged["model_calls"], tokens=charged["tokens"], lease_id=lease_id)
        return {"channel": cid, "version": version, "state": state, "code": code, "reason": reason}

    # ------------------------------------------------------------ delivery
    def _deliver(self, cid, stage: Path, index: Mapping) -> None:
        """Copy the checked files into the Agent's workspace and rewrite its derived index."""
        delivered = self.root / "delivered.json"
        try:
            merged = json.loads(delivered.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            merged = {}
        merged[cid] = index
        delivered.write_text(json.dumps(merged, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        combined = {"schema_version": INDEX_SCHEMA,
                    "how_to_read": "Derived observation channels, defined at run time. Each path is relative to "
                                   "your workspace root (" + DELIVERY_ROOT + "/<channel>/...); images open with "
                                   "your image-reading tool, texts read as text. provenance says which "
                                   "definition and inputs made each channel.",
                    "channels": [c for name in sorted(merged) for c in merged[name]["channels"]],
                    "images": [e for name in sorted(merged) for e in merged[name]["images"]],
                    "texts": [e for name in sorted(merged) for e in merged[name].get("texts", [])]}
        if any("audio" in merged[name] for name in merged):
            combined["how_to_read"] += " audio holds audio files."
            combined["audio"] = [e for name in sorted(merged) for e in merged[name].get("audio", [])]
        if any("video" in merged[name] for name in merged):
            combined["how_to_read"] += " video holds video files."
            combined["video"] = [e for name in sorted(merged) for e in merged[name].get("video", [])]
        (self.root / "index.json").write_text(json.dumps(combined, indent=2) + "\n", encoding="utf-8")
        if self.workspace is None:
            return
        target = self.workspace / DELIVERY_ROOT / cid
        if target.is_symlink():
            target.unlink()
        elif target.exists():
            shutil.rmtree(target)
        shutil.copytree(stage / DELIVERY_ROOT / cid, target, symlinks=False)
        index_path = self.workspace / DELIVERED_INDEX
        if index_path.is_symlink():
            index_path.unlink()
        temp = index_path.with_name(".index.json.tmp")
        temp.write_text(json.dumps(combined, indent=2) + "\n", encoding="utf-8")
        os.replace(temp, index_path)

    # ------------------------------------------------------------ status
    def status(self) -> dict:
        current = self.current()
        channels = self.channels(current["version"])
        states = self.states()
        sources = self.base_plan.sources
        return {
            "schema_version": STATUS_SCHEMA, "version": current["version"], "digest": current["digest"],
            "layer": self.layer_index,
            "visible": [{"id": name, "origin": (sources.get(name) or {}).get("origin"),
                         "paths": list((sources.get(name) or {}).get("paths") or ())}
                        for name in self.base_plan.visible(OUTER_AGENT)],
            "channels": [{"id": cid, "ref": entry["ref"], "modality": entry["definition"]["modality"],
                          "inputs": entry["definition"]["inputs"], "author": entry["author"],
                          **{key: value for key, value in (states.get(cid) or {}).items() if key != "at"}}
                         for cid, entry in sorted(channels.items())],
            "delivered_index": DELIVERED_INDEX,
            "limits": {"cpu": "<= 4", "gpu": 0, "network": "none (model calls go through the run's metered "
                       "driver, as model_requests between phases)", "max_inputs": MAX_INPUTS,
                       "max_files": MAX_FILES, "max_total_bytes": MAX_TOTAL_BYTES,
                       "max_model_calls": MAX_MODEL_CALLS, "max_output_tokens": MAX_CALL_OUTPUT_TOKENS},
            "define": "write a multivac_rsi.observation_channel.v1 definition (template) and run `multivac-rsi "
                      "observation define --channel <file.json> -m \"<why>\"`; it applies to this plan version "
                      "(digest) and its output appears in delivered_index when its state is delivered",
            "template": TEMPLATE, "protocol": PROTOCOL,
        }


class ObservationAction:
    """The ``observation.*`` operations of the Agent Gate: the run's own Agent and its derived channels."""

    OPERATIONS = gate_ops.OBSERVATION

    def __init__(self, derived: DerivedChannels, *, round_source: Callable[[], Any] | None = None):
        self.derived = derived
        self.round_source = round_source

    def _round(self):
        try:
            return self.round_source() if self.round_source is not None else None
        except Exception:  # noqa: BLE001 - a round number is a label, never a reason to refuse
            return None

    def describe(self) -> dict:
        return {"operations": list(self.OPERATIONS)}

    def call(self, op: str, payload: Mapping) -> Any:
        if op == "status":
            return self.derived.status()
        if op == "patch":
            return self.derived.install(payload.get("patch") or {}, author="agent", round_=self._round(),
                                        note=str(payload.get("message") or ""))
        raise DerivedChannelError("unknown observation operation; the operations are "
                                  + ", ".join(self.OPERATIONS))


def brief_line() -> str:
    """What the opening brief says about the capability, and no more."""
    modalities = " or ".join(DERIVED_MODALITIES)
    return ("Derived observation channels: besides the observations the task gives you, you can define your own "
            "channel -- a small script that reads observation sources you can already see (`multivac-rsi observation "
            f"status` lists them) and writes {modalities} files for you to look at. It runs in its own CPU-only, "
            "offline lease, is checked before it runs, and its output is delivered under observations/<id>/ in "
            "your submission workspace, indexed in observations/index.json there. Define one with `multivac-rsi observation define --channel "
            "<file.json> -m \"<why>\"`; `multivac-rsi observation status` shows the shape, the script protocol and the limits.")


__all__ = ["CHANNEL_SCHEMA", "DELIVERED_INDEX", "DELIVERY_ROOT", "DerivedChannelError", "DerivedChannels",
           "ObservationAction", "ROOT", "brief_line", "channel_record", "read_channel_definition"]
