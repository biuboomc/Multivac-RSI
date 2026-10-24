"""Host retention of worker-declared native evidence before lease release."""
from __future__ import annotations

import json
import os
from pathlib import Path, PurePosixPath
import shutil

from rsiplat.runner.trace_evidence import (
    ARCHIVE_REL, RECEIPT_REL, AgentEvidenceSpec, TraceEvidenceError, validate_native_trace,
)


def _resolve(compute, ref, resolver):
    if resolver is None:
        store = getattr(getattr(compute, "_gw", None), "artifacts", None)
        resolver = getattr(store, "resolve", None)
    if not callable(resolver):
        raise TraceEvidenceError("native retention requires a Host artifact resolver")
    return Path(resolver(ref))


def retain_worker_native_trace(compute, lease, *, workdir: str, destination: Path,
                               engine: str, session_id: str, spec: AgentEvidenceSpec,
                               secrets=(), resolver=None) -> dict:
    if spec.native_trace == "disabled":
        return {"mode": "disabled", "retained": False}
    destination.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(destination, 0o700)
    worker_error = None
    try:
        receipt_ref = compute.get(lease, str(PurePosixPath(workdir) / RECEIPT_REL))
        receipt_path = _resolve(compute, receipt_ref, resolver)
        if receipt_path.stat().st_size > 512 * 1024:
            raise TraceEvidenceError("worker evidence receipt exceeds limit")
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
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
        with retained.open("xb") as output, path.open("rb") as source:
            os.chmod(retained, 0o600)
            shutil.copyfileobj(source, output)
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
    status = destination / "retention_receipt.json"
    with status.open("w", encoding="utf-8") as stream:
        os.chmod(status, 0o600)
        json.dump(result, stream, indent=2)
        stream.write("\n")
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
    from rsiplat.runner.native_checkpoint import ARCHIVE_REL as CHECKPOINT_ARCHIVE, RECEIPT_REL as CHECKPOINT_RECEIPT, validate_native_checkpoint
    if spec.native_checkpoint=='disabled':return {'retained':False,'mode':'disabled'}
    destination=Path(destination);destination.mkdir(parents=True,exist_ok=True,mode=0o700);os.chmod(destination,0o700)
    try:
        receipt_ref=compute.get(lease,str(PurePosixPath(workdir)/CHECKPOINT_RECEIPT))
        receipt_path=_resolve(compute,receipt_ref,resolver)
        if receipt_path.stat().st_size>512*1024:raise TraceEvidenceError('checkpoint receipt exceeds limit')
        receipt=json.loads(receipt_path.read_text(encoding='utf-8'))
        if engine!='dsh' or receipt.get('ok') is not True or receipt.get('engine')!=engine or receipt.get('session_id')!=session_id:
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
            'error_type':type(error).__name__,'reason':'native checkpoint retention failed'}
    path=destination/'retention_receipt.json'
    with path.open('w',encoding='utf-8') as output:
        os.chmod(path,0o600);json.dump(result,output,indent=2);output.write('\n')
    if not result['retained'] and spec.native_checkpoint=='required':raise TraceEvidenceError('required native checkpoint was not retained')
    return result
