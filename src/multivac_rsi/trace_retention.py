"""Host retention of worker-declared native evidence before lease release."""
from __future__ import annotations

import json
import os
from pathlib import Path, PurePosixPath
import shutil
import sys
import threading
import time

from multivac_rsi.harness_engine import CHECKPOINT_NOT_APPLICABLE, exports_native_checkpoint
from multivac_rsi.loop_patch import atomic_write
from multivac_rsi.runner.trace_evidence import (
    ARCHIVE_REL, RECEIPT_REL, STREAM_ARCHIVE_REL, STREAM_RECEIPT_REL,
    AgentEvidenceSpec, TraceEvidenceError, validate_native_trace,
)

#: What a pulled snapshot is called on the Host, and the record beside it. The
#: name says it is a prefix of the session and not the session: a reader who
#: finds only this one must know the session did not get to export its own.
SNAPSHOT_REL = "session_evidence_snapshot.tar.gz"
SNAPSHOT_RECORD_REL = "snapshot.json"


#: Beside a pulled snapshot: how every pull of it went (:func:`_note_pull`).
PULLS_REL = "snapshot_pulls.json"
#: Error types already said on stderr, per (destination, kind): once each.
_SAID: set[tuple[str, str, str]] = set()
_PULLS_LOCK = threading.Lock()


def _note_pull(destination: Path, kind: str, outcome: str, error: BaseException | None = None) -> None:
    """Count one pull in ``destination/snapshot_pulls.json``; never raises.

    A pull either took a snapshot (``taken``), found none usable yet
    (``nothing_usable``: no receipt, or the ordinary receipt/archive race), or
    raised. A raise was swallowed with no trace, so a pull failing every time
    -- a full volume, a permission fault, a transport that never answers --
    looked exactly like a session with nothing to take. Now it is counted, and
    by exception type (``error_types``), with the last one's time and redacted
    text, and the first
    of each type is one JSON line on stderr. Whether a raise was the ordinary
    "not written yet" is not decided here: the count says what happened.
    ``write_failed`` is a snapshot that validated and could not be kept.
    """
    try:
        from multivac_rsi.loop_patch import atomic_write
        from multivac_rsi.provider_errors import redact_provider_text
        destination = Path(destination)
        path = destination / PULLS_REL
        with _PULLS_LOCK:
            try:
                state = json.loads(path.read_text(encoding="utf-8"))
                if not isinstance(state, dict):
                    state = {}
            except (OSError, ValueError):
                state = {}
            entry = state.setdefault(kind, {})
            entry["pulls"] = int(entry.get("pulls", 0)) + 1
            entry[outcome] = int(entry.get(outcome, 0)) + 1
            if error is not None:
                kinds = entry.setdefault("error_types", {})
                kinds[type(error).__name__] = int(kinds.get(type(error).__name__, 0)) + 1
                entry["last_raised"] = {"outcome": outcome, "error_type": type(error).__name__, "at": time.time(),
                                        "message": redact_provider_text(error)[-300:]}
            destination.mkdir(parents=True, exist_ok=True, mode=0o700)
            atomic_write(path, json.dumps(state, sort_keys=True) + "\n", mode=0o600)
            said = (str(destination), kind, outcome + ":" + type(error).__name__) if error is not None else None
            if said is not None and said not in _SAID:
                _SAID.add(said)
                print(json.dumps({"evidence_pull": outcome, "kind": kind, "error_type": type(error).__name__,
                                  "record": str(path)}), file=sys.stderr, flush=True)
    except Exception:  # noqa: BLE001 - counting a pull must never fail the pull
        return


def _resolve(compute, ref, resolver):
    if resolver is None:
        store = getattr(getattr(compute, "_gw", None), "artifacts", None)
        resolver = getattr(store, "resolve", None)
    if not callable(resolver):
        raise TraceEvidenceError("native retention requires a Host artifact resolver")
    return Path(resolver(ref))


def pull_native_trace_snapshot(compute, lease, *, workdir: str, destination: Path,
                               engine: str, session_id: str, spec: AgentEvidenceSpec,
                               secrets=(), resolver=None) -> dict | None:
    """Pull the worker's newest native-trace snapshot, or report that none is usable.

    Each snapshot the worker leaves is the whole session so far, so this is a
    complete archive of a prefix of the session and the same
    ``validate_native_trace`` reads it. Returns the record it wrote, or None
    when there is nothing to take yet -- which includes the ordinary race where
    the receipt is older than the archive beside it, because the worker renames
    the archive into place first. A None is not a failure; the next pull takes
    the pair that matches.

    It raises nothing a caller must handle: a snapshot is evidence collected
    beside a running session, and the session's own end-of-session export is
    unaffected by whether this succeeded.
    """
    if spec.native_trace == "disabled":
        return None
    try:
        record = _pull_trace_snapshot(compute, lease, workdir=workdir, destination=destination, engine=engine,
                                      session_id=session_id, spec=spec, secrets=secrets, resolver=resolver)
    except _Raised as raised:
        _note_pull(destination, "native_trace", raised.outcome, raised.error)
        return None
    _note_pull(destination, "native_trace", "nothing_usable" if record is None else "taken")
    return record


class _Raised(Exception):
    """What a pull raised, and where: ``raised`` before a snapshot was usable, ``write_failed`` after."""

    def __init__(self, outcome: str, error: BaseException):
        super().__init__(outcome)
        self.outcome, self.error = outcome, error


def _pull_trace_snapshot(compute, lease, *, workdir, destination, engine, session_id, spec, secrets, resolver):
    try:
        receipt_ref = compute.get(lease, str(PurePosixPath(workdir) / STREAM_RECEIPT_REL))
        receipt_path = _resolve(compute, receipt_ref, resolver)
        if receipt_path.stat().st_size > 512 * 1024:
            return None
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        if (receipt.get("engine") != engine or receipt.get("session_id") != session_id
                or receipt.get("ok") is not True):
            return None
        artifact = compute.get(lease, str(PurePosixPath(workdir) / STREAM_ARCHIVE_REL))
        path = _resolve(compute, artifact, resolver)
        if path.stat().st_size > spec.max_bytes + 1024 * 1024:
            return None
        verified = validate_native_trace(path, engine=engine, session_id=session_id,
                                         max_bytes=spec.max_bytes, secrets=secrets)
        if verified["archive_sha256"] != receipt.get("archive_sha256"):
            # The worker renamed a newer archive in before writing its receipt.
            return None
    except Exception as error:
        raise _Raised("raised", error) from None
    try:
        return _keep_trace_snapshot(destination, path, verified, engine=engine, session_id=session_id)
    except Exception as error:
        raise _Raised("write_failed", error) from None


def _keep_trace_snapshot(destination: Path, path: Path, verified: dict, *, engine: str, session_id: str) -> dict:
    destination.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(destination, 0o700)
    retained = destination / SNAPSHOT_REL
    staging = retained.with_suffix(retained.suffix + ".partial")
    with staging.open("wb") as output, path.open("rb") as source:
        os.chmod(staging, 0o600)
        shutil.copyfileobj(source, output)
    os.replace(staging, retained)
    record = {"schema_version": "multivac_rsi.native_trace_snapshot.v1", "engine": engine,
              "session_id": session_id, "archive_sha256": verified["archive_sha256"],
              "pulled_at": time.time(), "archive": SNAPSHOT_REL,
              "is_prefix_of_session": True,
              **{key: verified[key] for key in ("rows", "labels", "bytes") if key in verified}}
    text = destination / SNAPSHOT_RECORD_REL
    temporary = text.with_suffix(text.suffix + ".partial")
    with temporary.open("w", encoding="utf-8") as stream:
        os.chmod(temporary, 0o600)
        json.dump(record, stream, sort_keys=True)
        stream.write("\n")
    os.replace(temporary, text)
    return record


def accepted_native_trace_snapshot(destination: Path) -> dict | None:
    """The newest pulled snapshot, when the session's own export did not arrive.

    This is what makes a half-collected trace count: the archive is a complete,
    validated record of the session up to the moment it was pulled, so a
    channel that dies at the end costs the tail of a session rather than all of
    it. The record says so in ``is_prefix_of_session`` -- nothing here claims to
    be the session's own export.
    """
    record = destination / SNAPSHOT_RECORD_REL
    archive = destination / SNAPSHOT_REL
    if not record.is_file() or not archive.is_file():
        return None
    try:
        return dict(json.loads(record.read_text(encoding="utf-8")))
    except Exception:
        return None


def _worker_receipt(compute, lease, path: str, resolver, fact: dict):
    """The worker's export receipt, noting in ``fact`` what it says about the session.

    ``fact`` gets ``worker_receipt: "missing"`` when the worker wrote none (its
    runner never reached its export), and ``native_session: False`` plus the
    runner's ``startup_stop`` when the worker says no native session existed.
    The session's end reads these to keep the session's own stop rather than
    an evidence stop; see agent_process.finish_session.
    """
    try:
        receipt_path = _resolve(compute, compute.get(lease, path), resolver)
        size = receipt_path.stat().st_size
    except FileNotFoundError:
        fact["worker_receipt"] = "missing"
        raise
    if size > 512 * 1024:
        raise TraceEvidenceError("worker evidence receipt exceeds limit")
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    if isinstance(receipt, dict) and receipt.get("native_session") is False:
        fact["native_session"] = False
        if isinstance(receipt.get("startup_stop"), str):
            fact["startup_stop"] = receipt["startup_stop"][:80]
    return receipt, receipt_path


def retain_worker_native_trace(compute, lease, *, workdir: str, destination: Path,
                               engine: str, session_id: str, spec: AgentEvidenceSpec,
                               secrets=(), resolver=None) -> dict:
    if spec.native_trace == "disabled":
        return {"mode": "disabled", "retained": False}
    destination.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(destination, 0o700)
    worker_error = None
    session_fact = {}
    try:
        receipt, receipt_path = _worker_receipt(compute, lease, str(PurePosixPath(workdir) / RECEIPT_REL),
                                                resolver, session_fact)
        if receipt.get("engine") != engine or receipt.get("session_id") != session_id or receipt.get("ok") is not True:
            if isinstance(receipt.get("error"), str):
                worker_error = receipt["error"][:300]
            raise TraceEvidenceError("worker did not export the requested native session")
        artifact = compute.get(lease, str(PurePosixPath(workdir) / ARCHIVE_REL))
        path = _resolve(compute, artifact, resolver)
        if path.stat().st_size > spec.max_bytes + 1024 * 1024:
            raise TraceEvidenceError("worker evidence archive exceeds transfer limit")
        verified = validate_native_trace(path, engine=engine, session_id=session_id, max_bytes=spec.max_bytes, secrets=secrets)
        if verified["archive_sha256"] != receipt.get("archive_sha256"):
            raise TraceEvidenceError("worker export receipt differs from retained archive")
        retained = destination / "session_evidence.tar.gz"
        if retained.exists():
            raise FileExistsError(retained.name)
        # Whole or not at all: a copy cut short (a full volume, a killed
        # controller) used to stay under the final name, and the activity
        # reader then took it over the good snapshot beside it.
        atomic_write(retained, source=path, mode=0o600)
        # Compute.get made new per-artifact files; protect those private trace
        # copies when the platform owns the storage directory too.
        store = getattr(getattr(compute, "_gw", None), "artifacts", None)
        if store is not None:
            for private_path in (path, receipt_path):
                if private_path.resolve().is_relative_to(Path(store.root).resolve()):
                    os.chmod(private_path.parent, 0o700)
                    os.chmod(private_path, 0o600)
        result = {**verified, "mode": spec.native_trace, "retained": True,
                  "artifact_id": getattr(artifact, "id", None)}
    except Exception as error:
        result = {"ok": False, "retained": False, "mode": spec.native_trace,
                  "engine": engine, "session_id": session_id, "error_type": type(error).__name__,
                  "reason": "native trace retrieval or verification failed"}
        if isinstance(error, TraceEvidenceError):
            # Fixed text naming the failed check; the worker's own check when it failed there.
            result["error"] = str(error)
            if worker_error is not None:
                result["worker_error"] = worker_error
        result.update(session_fact)
    atomic_write(destination / "retention_receipt.json", json.dumps(result, indent=2) + "\n", mode=0o600)
    if not result.get("retained") and spec.native_trace == "required":
        raise TraceEvidenceError("required native session was not retained; inspect private retention receipt")
    return result


def retain_local_native_trace(workdir: Path, *, destination: Path, engine: str, session_id: str,
                              spec: AgentEvidenceSpec, secrets=()) -> dict:
    """Use the same verifier for the explicitly dev-open local transport."""
    class LocalFiles:
        def get(self, lease, path):
            return Path(path)
    return retain_worker_native_trace(LocalFiles(), None, workdir=str(workdir), destination=destination,
        engine=engine, session_id=session_id, spec=spec, secrets=secrets, resolver=lambda path: path)


def retain_worker_native_checkpoint(compute,lease,*,workdir,destination,engine,session_id,spec,secrets=(),resolver=None):
    from multivac_rsi.runner.native_checkpoint import ARCHIVE_REL as CHECKPOINT_ARCHIVE, RECEIPT_REL as CHECKPOINT_RECEIPT, validate_native_checkpoint
    if spec.native_checkpoint=='disabled':return {'retained':False,'mode':'disabled'}
    destination=Path(destination);destination.mkdir(parents=True,exist_ok=True,mode=0o700);os.chmod(destination,0o700)
    session_fact={}
    if not exports_native_checkpoint(engine) and spec.native_checkpoint!='required':
        # Nothing to retain and nothing attempted: not a retention failure.
        result={'ok':True,'retained':False,'mode':spec.native_checkpoint,'status':CHECKPOINT_NOT_APPLICABLE,
            'engine':engine,'session_id':session_id,'reason':'engine does not export native checkpoints'}
        path=destination/'retention_receipt.json'
        with path.open('w',encoding='utf-8') as output:
            os.chmod(path,0o600);json.dump(result,output,indent=2);output.write('\n')
        return result
    try:
        receipt,receipt_path=_worker_receipt(compute,lease,str(PurePosixPath(workdir)/CHECKPOINT_RECEIPT),resolver,session_fact)
        if not exports_native_checkpoint(engine) or receipt.get('ok') is not True or receipt.get('engine')!=engine or receipt.get('session_id')!=session_id:
            raise TraceEvidenceError('worker did not export selected native checkpoint')
        ref=compute.get(lease,str(PurePosixPath(workdir)/CHECKPOINT_ARCHIVE))
        source=_resolve(compute,ref,resolver)
        verified=validate_native_checkpoint(source,session_id=session_id,max_bytes=spec.max_bytes,secrets=secrets)
        if any(receipt.get(key)!=value for key,value in verified.items()):
            raise TraceEvidenceError('checkpoint receipt differs from retained bytes')
        target=destination/'native_checkpoint.tar.gz'
        with target.open('xb') as output,source.open('rb') as stream:
            os.chmod(target,0o600);shutil.copyfileobj(stream,output)
        store=getattr(getattr(compute,'_gw',None),'artifacts',None)
        if store is not None:
            for path in (source,receipt_path):
                if path.resolve().is_relative_to(Path(store.root).resolve()):
                    os.chmod(path.parent,0o700);os.chmod(path,0o600)
        result={**verified,'retained':True,'mode':spec.native_checkpoint,'artifact_id':getattr(ref,'id',None)}
    except Exception as error:
        result={'ok':False,'retained':False,'mode':spec.native_checkpoint,'engine':engine,'session_id':session_id,
            'error_type':type(error).__name__,'reason':'native checkpoint retention failed',**session_fact}
    path=destination/'retention_receipt.json'
    with path.open('w',encoding='utf-8') as output:
        os.chmod(path,0o600);json.dump(result,output,indent=2);output.write('\n')
    if not result['retained'] and spec.native_checkpoint=='required':raise TraceEvidenceError('required native checkpoint was not retained')
    return result


#: The newest pulled checkpoint snapshot on the Host, and the record beside it.
CHECKPOINT_SNAPSHOT_REL = "native_checkpoint_snapshot.tar.gz"
CHECKPOINT_SNAPSHOT_RECORD_REL = "native_checkpoint_snapshot.json"


def pull_native_checkpoint_snapshot(compute, lease, *, workdir: str, destination: Path, engine: str,
                                    session_id: str, spec: AgentEvidenceSpec, secrets=(), resolver=None) -> dict | None:
    """Pull the worker's newest per-turn checkpoint snapshot; None when none is usable.

    Mirrors pull_native_trace_snapshot: validated exactly as the end-of-session
    checkpoint is, a receipt/archive mismatch is the ordinary race and is
    retried on the next pull, and nothing here raises.
    """
    from multivac_rsi.runner.native_checkpoint import (STREAM_ARCHIVE_REL as CP_ARCHIVE,
        STREAM_RECEIPT_REL as CP_RECEIPT, validate_native_checkpoint)
    if spec.native_checkpoint == "disabled" or not exports_native_checkpoint(engine):
        return None
    try:
        record = _pull_checkpoint_snapshot(compute, lease, workdir=workdir, destination=destination,
                                           engine=engine, session_id=session_id, spec=spec, secrets=secrets,
                                           resolver=resolver)
    except _Raised as raised:
        _note_pull(destination, "native_checkpoint", raised.outcome, raised.error)
        return None
    _note_pull(destination, "native_checkpoint", "nothing_usable" if record is None else "taken")
    return record


def _pull_checkpoint_snapshot(compute, lease, *, workdir, destination, engine, session_id, spec, secrets, resolver):
    from multivac_rsi.runner.native_checkpoint import (STREAM_ARCHIVE_REL as CP_ARCHIVE,
        STREAM_RECEIPT_REL as CP_RECEIPT, validate_native_checkpoint)
    try:
        receipt_path = _resolve(compute, compute.get(lease, str(PurePosixPath(workdir) / CP_RECEIPT)), resolver)
        if receipt_path.stat().st_size > 512 * 1024:
            return None
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        if receipt.get("ok") is not True or receipt.get("engine") != engine or receipt.get("session_id") != session_id:
            return None
        path = _resolve(compute, compute.get(lease, str(PurePosixPath(workdir) / CP_ARCHIVE)), resolver)
        verified = validate_native_checkpoint(path, session_id=session_id, max_bytes=spec.max_bytes, secrets=secrets)
        if any(receipt.get(key) != value for key, value in verified.items()):
            return None
    except Exception as error:
        raise _Raised("raised", error) from None
    try:
        return _keep_checkpoint_snapshot(destination, path, verified)
    except Exception as error:
        raise _Raised("write_failed", error) from None


def _keep_checkpoint_snapshot(destination: Path, path: Path, verified: dict) -> dict:
    destination.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(destination, 0o700)
    retained = destination / CHECKPOINT_SNAPSHOT_REL
    staging = retained.with_suffix(retained.suffix + ".partial")
    with staging.open("wb") as output, path.open("rb") as source:
        os.chmod(staging, 0o600)
        shutil.copyfileobj(source, output)
    os.replace(staging, retained)
    record = {**verified, "schema_version_record": "multivac_rsi.native_checkpoint_snapshot.v1",
              "pulled_at": time.time(), "archive": CHECKPOINT_SNAPSHOT_REL, "is_prefix_of_session": True}
    text = destination / CHECKPOINT_SNAPSHOT_RECORD_REL
    temporary = text.with_suffix(text.suffix + ".partial")
    with temporary.open("w", encoding="utf-8") as stream:
        os.chmod(temporary, 0o600)
        json.dump(record, stream, sort_keys=True)
        stream.write("\n")
    os.replace(temporary, text)
    return record


def accept_native_checkpoint_snapshot(destination: Path, *, session_id: str, spec: AgentEvidenceSpec,
                                      secrets=()) -> dict | None:
    """Make the newest pulled checkpoint snapshot the retained checkpoint, or None.

    Called only when the end-of-session checkpoint was not retained. The
    snapshot is re-validated, installed where the end-of-session copy would be
    (``native_checkpoint.tar.gz``) and the retention receipt says it is a prefix
    of the session, so a continuation resumes from the last whole turn instead
    of having nothing.
    """
    from multivac_rsi.runner.native_checkpoint import validate_native_checkpoint
    destination = Path(destination)
    archive = destination / CHECKPOINT_SNAPSHOT_REL
    receipt_path = destination / "retention_receipt.json"
    target = destination / "native_checkpoint.tar.gz"
    if not archive.is_file() or archive.is_symlink() or target.exists() or target.is_symlink():
        return None
    try:
        verified = validate_native_checkpoint(archive, session_id=session_id, max_bytes=spec.max_bytes, secrets=secrets)
        previous = json.loads(receipt_path.read_text(encoding="utf-8")) if receipt_path.is_file() else {}
    except Exception:
        return None
    with target.open("xb") as output, archive.open("rb") as source:
        os.chmod(target, 0o600)
        shutil.copyfileobj(source, output)
    result = {**verified, "retained": True, "mode": spec.native_checkpoint, "source": "stream_snapshot",
              "is_prefix_of_session": True,
              "end_of_session_error": previous.get("error_type") or previous.get("reason")}
    temporary = receipt_path.with_suffix(".partial")
    with temporary.open("w", encoding="utf-8") as output:
        os.chmod(temporary, 0o600)
        json.dump(result, output, indent=2)
        output.write("\n")
    os.replace(temporary, receipt_path)
    return result
