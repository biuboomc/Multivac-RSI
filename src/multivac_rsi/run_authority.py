"""Host-owned startup authority and strict identity checks on resume.

Integrity hashes detect stale/damaged configuration, not a compromised Host.
Storage protection and worker isolation remain execution-backend requirements.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

from multivac_rsi.config_snapshot import freeze_json, thaw_json
from multivac_rsi.run_intent import RunIntent
from multivac_rsi.spec import TaskSpec
from multivac_rsi import legacy_identifiers


SCHEMA_VERSION = "multivac_rsi.run_authority.v1"


class RunAuthorityError(ValueError):
    """Missing, damaged or conflicting startup authority."""


@dataclass(frozen=True)
class RunAuthority:
    configuration: Mapping[str, object]

    def __post_init__(self) -> None:
        if not isinstance(self.configuration, Mapping):
            raise RunAuthorityError("authority configuration must be an object")
        object.__setattr__(self, "configuration", freeze_json(self.configuration))

    @classmethod
    def from_configuration(cls, task: TaskSpec, run_intent: RunIntent | None = None) -> "RunAuthority":
        if run_intent is not None:
            if (run_intent.run_id, run_intent.task_id) != (task.run_id, task.task_id):
                raise RunAuthorityError("authority run intent identity does not match task")
        return cls({
            "task_spec": task.to_dict(),
            "run_intent": run_intent.to_dict() if run_intent is not None else None,
        })

    def to_dict(self) -> dict[str, object]:
        return thaw_json(self.configuration)  # type: ignore[return-value]

    @property
    def fingerprint(self) -> str:
        canonical = json.dumps(self.to_dict(), ensure_ascii=False, sort_keys=True,
                               separators=(",", ":"), allow_nan=False)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def document(self) -> dict[str, object]:
        return {"schema_version": SCHEMA_VERSION, "sha256": self.fingerprint,
                "configuration": self.to_dict()}


def bind_run_authority(run_dir: str | Path, authority: RunAuthority, *, resume: bool = False) -> Path:
    """Validate before any state overwrite; never bootstrap authority on resume."""
    root = Path(run_dir)
    path = root / "control" / "authority.json"
    if resume:
        try:
            document = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(document, dict) or legacy_identifiers.current(document.get("schema_version")) != SCHEMA_VERSION:
                raise RunAuthorityError("invalid authority schema")
            stored = RunAuthority(document["configuration"])
            if document.get("sha256") != stored.fingerprint:
                raise RunAuthorityError("authority integrity mismatch")
            if stored.fingerprint != authority.fingerprint:
                raise RunAuthorityError("requested configuration differs from startup authority")
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise RunAuthorityError(f"cannot resume authority: {exc}") from exc
        return path
    # Reject old runs too: creating a new snapshot must not legitimise or reset
    # an existing ledger/configuration. Empty backend directories are harmless.
    #
    # ``control`` is no longer evidence of a run by itself. The controller claims
    # ownership of the directory before it writes anything else -- that is what
    # keeps two controllers off one run -- and the claim lives in ``control/``.
    # A control directory holding nothing but that claim carries no
    # configuration and no accounting, so it is not a run.
    from multivac_rsi.run_takeover import only_ownership_records
    state_names = ("task_spec.json", "ledger.jsonl", "workspace", "artifacts")
    control = root / "control"
    existing = any((root / name).exists() for name in state_names)
    if control.exists() and not only_ownership_records(control):
        existing = True
    if existing:
        raise RunAuthorityError("authority requires a new run directory; use resume for an existing run")
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("x", encoding="utf-8") as stream:
            stream.write(json.dumps(authority.document(), ensure_ascii=False, sort_keys=True, indent=2) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
    except FileExistsError as exc:
        raise RunAuthorityError("authority already exists; refusing startup overwrite") from exc
    return path
