"""What a controller holds right now, written where its successor can read it.

``ledger.jsonl`` records a lease when it **settles** (``Budget.charge_lease``),
so a lease that was requested and is still held leaves nothing behind. The
hash-chained journal beside it (:mod:`multivac_rsi.compute.retention_journal`) is
written only when the backend declares ``retained_resources``, and no backend
in this tree does -- ``run_facts`` says as much: "control/compute_leases is an
empty directory once the run is over, and the live holdings live in the running
host's gateway rather than in any file".

That is survivable for a run that ends its own leases. It is not survivable for
a 39-93 hour run whose controller is killed: the next controller cannot name,
let alone release, the jobs its predecessor is still holding, and nothing else
will -- ``PolicyGateway.sweep`` runs only when someone asks the gateway
something, and the only remaining backstop is the backend's own placeholder
lifetime (``sleep(timeout_s + 600)``).

So this is deliberately the smallest durable fact that fixes that: one small
file per held lease, named by lease id, holding the backend handle a successor
needs to destroy it and the fingerprint that proves which resource it was. It
is not a resume of the lease -- :mod:`multivac_rsi.run_takeover` releases what it
finds and the successor leases afresh.

Each write is atomic (write, fsync, replace, fsync the directory), because the
case this exists for is the process dying at an arbitrary moment.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

#: Schema of one held-lease record.
SCHEMA = "multivac_rsi.held_lease.v1"
#: Where the records live, relative to the run directory.
HELD_DIR = "control/compute_leases/open"

#: A lease id is a file name, so it must be one path component.
_FORBIDDEN = {"", ".", ".."}


def held_dir(run_dir) -> Path:
    """The directory holding one record per lease this run holds."""
    return Path(run_dir) / HELD_DIR


def _name(lease_id: str) -> str:
    text = str(lease_id)
    if text in _FORBIDDEN or "/" in text or "\0" in text:
        raise ValueError("a lease id must be one path component")
    return text + ".json"


class HeldLeases:
    """The leases one controller holds, one file each, atomically written."""

    def __init__(self, root):
        self.root = Path(root)

    # ---- the holder's side ---------------------------------------------------
    def record(self, payload: dict) -> Path:
        """Write (or replace) the record of one held lease."""
        body = {"schema_version": SCHEMA, **payload}
        if not body.get("lease_id"):
            raise ValueError("a held lease record needs its lease id")
        path = self.root / _name(body["lease_id"])
        self.root.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".json.tmp")
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(body, stream, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
        self._fsync_dir()
        return path

    def drop(self, lease_id) -> bool:
        """Forget one lease, because it has settled. True when there was one."""
        path = self.root / _name(lease_id)
        try:
            path.unlink()
        except FileNotFoundError:
            return False
        self._fsync_dir()
        return True

    # ---- the successor's side ------------------------------------------------
    def entries(self) -> list[dict]:
        """Every record that survived, sorted by lease id. Unreadable files are skipped."""
        out = []
        if not self.root.is_dir():
            return out
        for path in sorted(self.root.glob("*.json")):
            try:
                body = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue  # a torn write from the death this exists for
            if isinstance(body, dict) and body.get("lease_id"):
                out.append(body)
        return out

    def _fsync_dir(self) -> None:
        try:
            fd = os.open(self.root, os.O_RDONLY)
        except OSError:
            return
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


__all__ = ["HELD_DIR", "HeldLeases", "SCHEMA", "held_dir"]
