"""The held-out fingerprint check: training data may not carry held-out evaluation material.

An evaluation plugin whose held-out instances could reach an Agent's training
data indirectly -- a session transcript that quotes an instance, a target copied
out of a feedback row -- records **fingerprints** of every held-out instance in
the run's Host-private control directory when it freezes its splits
(:func:`record_fingerprints`). The training service checks every
``train.submit`` data snapshot against them (:class:`HeldOutGuard`) before a
training lease is requested, and refuses the submission on any match.

A fingerprint is what identifies one instance without being its answer:

``strings``
    exact texts, such as the instance id;
``numbers``
    numeric tuples that define the instance, such as a target colour's
    ``[L, a, b]``. A tuple matches when the same count of consecutive numbers
    in a data file each lie within ``tolerance`` of it, so reformatting
    (``52.3`` against ``52.30``) does not hide it;
``files``
    sha256 of each binary file of the instance (an image), matched against a
    data file's own bytes, plus a base64 probe: the base64 of a 3-byte-aligned
    run from the middle of the file, which appears verbatim in any base64
    encoding of the whole file (an inline image in a transcript).

The record sits under ``control/``, which no Agent mount reaches. A refusal
names the data file and the kind of match and never the held-out value; the
Host journal names the instance.
"""
from __future__ import annotations

import base64
import hashlib
import json
import math
import os
import re
from pathlib import Path
from multivac_rsi import legacy_identifiers

SCHEMA = "multivac_rsi.heldout_fingerprints.v1"
RECORD = "control/heldout_fingerprints.json"
#: Numbers within this distance match (target values are published to 2 decimals).
DEFAULT_TOLERANCE = 0.005
#: Bytes of an image, from its middle, encoded as its base64 probe.
PROBE_BYTES = 60
_NUMBER = re.compile(rb"-?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?")
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")


class HeldOutLeak(ValueError):
    """Training data carries a held-out instance's fingerprint.

    ``public_message`` names the data file and the kind of match only;
    ``instance`` and ``split`` are for the Host journal.
    """

    def __init__(self, *, path: str, kind: str, instance: str, split: str):
        self.public_message = ("training data holds material of a held-out evaluation instance (%s match in %s); "
                               "build training data from Agent-visible splits only" % (kind, path))
        super().__init__(self.public_message)
        self.path, self.kind, self.instance, self.split = path, kind, instance, split


def base64_probe(data: bytes) -> str | None:
    """A base64 run that occurs in any base64 encoding of ``data`` taken from its start."""
    if len(data) < 3 * PROBE_BYTES:
        return None
    start = (len(data) // 2) // 3 * 3
    return base64.b64encode(data[start:start + PROBE_BYTES]).decode("ascii")


def file_fingerprint(path) -> dict:
    data = Path(path).read_bytes()
    out = {"sha256": hashlib.sha256(data).hexdigest()}
    probe = base64_probe(data)
    if probe is not None:
        out["base64_probe"] = probe
    return out


def _instance(raw, index) -> dict:
    label = "held-out fingerprint %d" % index
    if not isinstance(raw, dict) or set(raw) - {"id", "split", "strings", "numbers", "files"}:
        raise ValueError(label + " is {id, split, strings?, numbers?, files?}")
    if not isinstance(raw.get("id"), str) or not _ID.fullmatch(raw["id"]):
        raise ValueError(label + ".id must be an instance identifier")
    if not isinstance(raw.get("split"), str) or not raw["split"]:
        raise ValueError(label + ".split must name the held-out split")
    strings = raw.get("strings", [])
    if not isinstance(strings, list) or any(not isinstance(s, str) or len(s) < 4 for s in strings):
        raise ValueError(label + ".strings are texts of at least four characters")
    numbers = raw.get("numbers", [])
    if not isinstance(numbers, list) or any(
            not isinstance(row, list) or len(row) < 2
            or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in row)
            for row in numbers):
        raise ValueError(label + ".numbers are tuples of at least two finite numbers")
    files = raw.get("files", [])
    if not isinstance(files, list) or any(
            not isinstance(item, dict) or set(item) - {"sha256", "base64_probe"}
            or not re.fullmatch(r"[0-9a-f]{64}", str(item.get("sha256", ""))) for item in files):
        raise ValueError(label + ".files are {sha256, base64_probe?}")
    return {"id": raw["id"], "split": raw["split"], "strings": list(strings),
            "numbers": [[float(v) for v in row] for row in numbers], "files": [dict(item) for item in files]}


def record_fingerprints(run_dir, instances, *, tolerance=DEFAULT_TOLERANCE, source="") -> Path:
    """Write the run's held-out fingerprints (Host-private) and return the record's path."""
    if isinstance(tolerance, bool) or not isinstance(tolerance, (int, float)) or not 0 <= tolerance < 1:
        raise ValueError("held-out fingerprint tolerance must be a number from 0 to 1")
    checked = [_instance(item, index) for index, item in enumerate(instances)]
    if not checked:
        raise ValueError("a held-out fingerprint record needs at least one instance")
    path = Path(run_dir) / RECORD
    path.parent.mkdir(parents=True, exist_ok=True)
    body = {"schema_version": SCHEMA, "source": str(source), "tolerance": float(tolerance), "instances": checked}
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(body, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)
    return path


#: What this check compares, said in the records it appears in. A pass is "no
#: recorded fingerprint appears in these bytes", which is not "this data carries
#: no held-out content": the comparison is against the submitted snapshot's raw
#: bytes, so held-out material that was compressed, tokenised, re-encoded,
#: translated or paraphrased on its way into the data is not seen.
#: Both sentences are recorded in the run's journal, whose rows cut a field at
#: 240 characters -- a record that explains itself only up to the cut explains
#: nothing -- so they are written to fit.
COMPARES = ("raw bytes of the submitted snapshot against the recorded fingerprints; material "
            "compressed, tokenised, re-encoded or reworded on the way in is not seen, so no "
            "match is not evidence that the data carries no held-out content")

#: Why no check was performed, when none was. The record is written by the
#: evaluation plugin that froze the splits (:func:`record_fingerprints`), and
#: only plugins which do that have a guard to load: for a task whose evaluation
#: records no fingerprints there is nothing to check against, and that is the
#: state every weights task was in -- unchecked, and saying nothing about it.
NO_RECORD = ("held-out check not performed: no fingerprint record was loaded for this run. An "
             "evaluation plugin writes one when it freezes its splits; an evaluation that "
             "writes none leaves training unchecked, which is not the same as clean")


class HeldOutGuard:
    """Refuse training data that carries any recorded held-out fingerprint."""

    def __init__(self, record: dict):
        if legacy_identifiers.current(record.get("schema_version")) != SCHEMA:
            raise ValueError("held-out fingerprint record has an unknown schema")
        self.tolerance = float(record["tolerance"])
        self.instances = [_instance(item, index) for index, item in enumerate(record["instances"])]
        self.digest = hashlib.sha256(json.dumps(record, sort_keys=True).encode("utf-8")).hexdigest()
        self._strings = [(s.encode("utf-8"), item) for item in self.instances for s in item["strings"]]
        self._probes = [(f["base64_probe"].encode("ascii"), item) for item in self.instances for f in item["files"]
                        if "base64_probe" in f]
        self._files = {f["sha256"]: item for item in self.instances for f in item["files"]}
        # Index every tuple by its first value on a grid as coarse as the tolerance.
        self._step = max(self.tolerance, 1e-9)
        self._tuples = {}
        for item in self.instances:
            for row in item["numbers"]:
                self._tuples.setdefault(round(row[0] / self._step), []).append((row, item))

    @classmethod
    def load(cls, run_dir) -> "HeldOutGuard | None":
        """The run's guard, or None when no plugin recorded held-out fingerprints."""
        path = Path(run_dir) / RECORD
        if not path.is_file() or path.is_symlink():
            return None
        return cls(json.loads(path.read_text(encoding="utf-8")))

    def describe(self) -> dict:
        return {"held_out_instances": len(self.instances), "record_sha256": self.digest,
                "checks": ["strings", "numbers", "files", "base64_probes"],
                # Said wherever this is reported, so that a pass is not read as
                # a statement about the data that it is not.
                "compares": COMPARES}

    def check(self, root) -> None:
        """Raise :class:`HeldOutLeak` on the first data file under ``root`` that matches."""
        root = Path(root)
        files = [root] if root.is_file() else sorted(p for p in root.rglob("*") if p.is_file() and not p.is_symlink())
        for path in files:
            rel = path.name if path == root else path.relative_to(root).as_posix()
            data = path.read_bytes()
            item = self._files.get(hashlib.sha256(data).hexdigest())
            if item is not None:
                raise HeldOutLeak(path=rel, kind="file", instance=item["id"], split=item["split"])
            for needle, item in self._strings:
                if needle in data:
                    raise HeldOutLeak(path=rel, kind="string", instance=item["id"], split=item["split"])
            for needle, item in self._probes:
                if needle in data:
                    raise HeldOutLeak(path=rel, kind="inline image", instance=item["id"], split=item["split"])
            if self._tuples:
                self._check_numbers(rel, data)

    def _check_numbers(self, rel, data):
        values = []
        for match in _NUMBER.finditer(data):
            try:
                values.append(float(match.group()))
            except ValueError:
                values.append(math.nan)
        tolerance = self.tolerance + 1e-12
        for index, value in enumerate(values):
            if not math.isfinite(value):
                continue
            key = round(value / self._step)
            for near in (key - 1, key, key + 1):
                for row, item in self._tuples.get(near, ()):
                    if index + len(row) > len(values):
                        continue
                    if all(abs(values[index + k] - row[k]) <= tolerance for k in range(len(row))):
                        raise HeldOutLeak(path=rel, kind="numbers", instance=item["id"], split=item["split"])
