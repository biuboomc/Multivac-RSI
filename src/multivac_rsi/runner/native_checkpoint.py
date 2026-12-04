"""Exact private DSH text-session checkpoints, separate from sanitized audit logs.

Checkpoint restoration never recreates research files or resets run authority.
Attachment-bearing sessions need a richer harness checkpoint and are refused.
"""
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import tarfile

from multivac_rsi.runner.trace_evidence import TraceEvidenceError, _decode, _read_source, _relative, _text_values, SK_TOKEN_PATTERN, BEARER_PATTERN
from multivac_rsi import legacy_identifiers

SCHEMA='multivac_rsi.native_checkpoint.v1'
ARCHIVE_REL='.rsi/native_checkpoint.tar.gz'
RECEIPT_REL='.rsi/native_checkpoint_receipt.json'


class NativeCheckpointCredentialError(TraceEvidenceError):
    """Safe diagnostic metadata; matched text is never retained on the error."""

    def __init__(self, *, known_values_checked, known_value_matched, pattern_families):
        super().__init__('checkpoint contains credentials; exact bytes cannot be redacted')
        self.known_values_checked = bool(known_values_checked)
        self.known_value_matched = bool(known_value_matched)
        self.pattern_families = tuple(pattern_families)


def _session(raw,*,session_id,max_bytes,secrets=()):
    if len(raw)>max_bytes:raise TraceEvidenceError('checkpoint exceeds compressed byte limit')
    decoded=_decode(raw,'zstd_jsonl',max_bytes)
    text=decoded.decode('utf-8')
    def constant(value):raise ValueError('nonfinite native record')
    try:
        rows=[json.loads(line,parse_constant=constant) for line in decoded.split(b'\n') if line.strip()]
    except ValueError:
        raise TraceEvidenceError('invalid native session records') from None
    values=(text,*_text_values(rows))
    known_values = tuple(secret for secret in secrets if secret)
    known_value_matched = any(secret in value for secret in known_values for value in values)
    families = tuple(name for name, pattern in (
        ('sk_token', SK_TOKEN_PATTERN),
        ('bearer', BEARER_PATTERN),
    ) if any(re.search(pattern, value) for value in values))
    if known_value_matched or families:
        raise NativeCheckpointCredentialError(known_values_checked=bool(known_values),
            known_value_matched=known_value_matched, pattern_families=families)
    if not rows or any(not isinstance(row,dict) for row in rows):raise TraceEvidenceError('invalid native session records')
    header=rows[0]
    if header.get('type')!='session' or header.get('version')!=3 or header.get('id')!=session_id or not isinstance(header.get('cwd'),str):
        raise TraceEvidenceError('native checkpoint header identity differs')
    if header.get('parentSession') is not None or header.get('delegationDepth',0)!=0:
        raise TraceEvidenceError('checkpoint must describe a root session')
    sequences=[row.get('seq') for row in rows[1:]]
    if not sequences or any(type(seq) is not int for seq in sequences) or sequences!=list(range(len(sequences))):
        raise TraceEvidenceError('native checkpoint sequence is not a complete prefix')
    transitions=[row['type'] for row in rows[1:] if row.get('type') in {'turn/start','turn/end'}]
    if not transitions or transitions[-1]!='turn/end':raise TraceEvidenceError('native checkpoint has a running or unfinished turn')
    def dependencies(value):
        if isinstance(value,dict):
            if 'attachment' in value or value.get('type') in {'image','audio','video'}:return True
            return any(dependencies(child) for child in value.values())
        return isinstance(value,list) and any(dependencies(child) for child in value)
    if dependencies(rows):raise TraceEvidenceError('native checkpoint requires unsupported attachment dependencies')
    return {'minimum_seq':len(sequences),'cwd':header['cwd']}


def _is_valid_epoch_session_id(candidate: object, base_session_id: str) -> bool:
    if not isinstance(base_session_id, str) or not base_session_id:
        return False
    return isinstance(candidate, str) and (
        candidate == base_session_id
        or re.fullmatch(re.escape(base_session_id) + r"-r[1-9][0-9]*", candidate) is not None
    )


def export_native_checkpoint(harness,*,session_id,destination,max_bytes,secrets=()):
    if not getattr(harness.capabilities(),'native_checkpoint_export',False):raise TraceEvidenceError('native checkpoint is unsupported by this harness')
    active_fn=getattr(harness,'active_session_id',None)
    active_sid=active_fn(session_id) if callable(active_fn) else session_id
    if not _is_valid_epoch_session_id(active_sid,session_id):
        raise TraceEvidenceError('native checkpoint session identity differs')
    sources=[source for source in harness.trace_sources(session_id)
        if source.kind=='native_jsonl' and source.format=='zstd_jsonl' and _relative(source.relative_path).parent.name==active_sid]
    if len(sources)!=1:raise TraceEvidenceError('native checkpoint source is missing or ambiguous')
    source=sources[0];relative=_relative(source.relative_path)
    if relative.parts[0]!='sessions' or relative.parent.name!=active_sid or relative.name!='session.v3.jsonl.zstd':
        raise TraceEvidenceError('native checkpoint path identity differs')
    raw=_read_source(source,max_bytes)
    state=_session(raw,session_id=active_sid,max_bytes=max_bytes,secrets=secrets)
    manifest={'schema_version':SCHEMA,'engine':'dsh','session_id':active_sid,'format':'dsh_native_text',
        'session_relative_path':relative.as_posix(),'session_sha256':hashlib.sha256(raw).hexdigest(),
        'bytes':len(raw),**state}
    destination=Path(destination);destination.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
    with destination.open('xb') as stream:
        os.chmod(destination,0o600)
        with tarfile.open(fileobj=stream,mode='w:gz') as archive:
            for name,blob in [('manifest.json',(json.dumps(manifest,sort_keys=True)+'\n').encode()),(relative.as_posix(),raw)]:
                entry=tarfile.TarInfo(name);entry.size=len(blob);entry.mode=0o600
                archive.addfile(entry,io.BytesIO(blob))
    return {'ok':True,**manifest,'archive_sha256':hashlib.sha256(destination.read_bytes()).hexdigest()}


def validate_native_checkpoint(path,*,session_id,max_bytes,secrets=()):
    path=Path(path)
    if path.stat().st_size>max_bytes+1024*1024:raise TraceEvidenceError('checkpoint archive exceeds transfer limit')
    with tarfile.open(path,'r:gz') as archive:
        members=archive.getmembers()
        if len(members)!=2 or len({item.name for item in members})!=2 or any(not item.isfile() for item in members):
            raise TraceEvidenceError('invalid checkpoint archive members')
        for item in members:_relative(item.name)
        entry=archive.getmember('manifest.json')
        if entry.size>512*1024:raise TraceEvidenceError('checkpoint manifest exceeds limit')
        manifest=json.load(archive.extractfile(entry))
        if (not isinstance(manifest,dict)
                or (legacy_identifiers.current(manifest.get('schema_version')),manifest.get('engine'),manifest.get('format'))!=(SCHEMA,'dsh','dsh_native_text')
                or not _is_valid_epoch_session_id(manifest.get('session_id'),session_id)):
            raise TraceEvidenceError('checkpoint identity differs')
        manifest_sid=manifest['session_id']
        relative=_relative(manifest['session_relative_path'])
        if relative.parts[0]!='sessions' or relative.parent.name!=manifest_sid or relative.name!='session.v3.jsonl.zstd':
            raise TraceEvidenceError('checkpoint path identity differs')
        entry=archive.getmember(relative.as_posix())
        if entry.size>max_bytes:raise TraceEvidenceError('checkpoint member exceeds limit')
        raw=archive.extractfile(entry).read()
        if manifest.get('bytes')!=len(raw) or manifest.get('session_sha256')!=hashlib.sha256(raw).hexdigest():
            raise TraceEvidenceError('checkpoint content digest differs')
        state=_session(raw,session_id=manifest_sid,max_bytes=max_bytes,secrets=secrets)
        if any(manifest.get(key)!=value for key,value in state.items()):raise TraceEvidenceError('checkpoint native state metadata differs')
    return {'ok':True,**manifest,'archive_sha256':hashlib.sha256(path.read_bytes()).hexdigest()}


def install_native_checkpoint(path,*,profile,session_id,max_bytes,secrets=()):
    verified=validate_native_checkpoint(path,session_id=session_id,max_bytes=max_bytes,secrets=secrets)
    profile=Path(profile)
    if profile.is_symlink():raise TraceEvidenceError('checkpoint profile cannot be a symlink')
    profile.mkdir(parents=True,exist_ok=True)
    relative=PurePosixPath(verified['session_relative_path']);cursor=profile
    for part in relative.parts[:-1]:
        cursor=cursor/part
        if cursor.is_symlink():raise TraceEvidenceError('checkpoint install cannot traverse symlinks')
        cursor.mkdir(exist_ok=True)
    destination=cursor/relative.name
    if destination.exists() or destination.is_symlink():raise TraceEvidenceError('checkpoint cannot overwrite an existing session')
    with tarfile.open(path,'r:gz') as archive:
        raw=archive.extractfile(relative.as_posix()).read()
    if hashlib.sha256(raw).hexdigest()!=verified['session_sha256']:raise TraceEvidenceError('checkpoint changed after validation')
    with destination.open('xb') as output:
        os.chmod(destination,0o600);output.write(raw)
    return {key:verified[key] for key in ('session_id','session_relative_path','session_sha256','minimum_seq')}


#: Where the worker leaves the newest checkpoint while the session runs, beside
#: the native-trace stream snapshot (runner.trace_evidence.STREAM_ARCHIVE_REL).
STREAM_ARCHIVE_REL='.rsi/native_checkpoint_stream.tar.gz'
STREAM_RECEIPT_REL='.rsi/native_checkpoint_stream_receipt.json'


def export_native_checkpoint_snapshot(harness,*,session_id,workdir,max_bytes,secrets=()):
    """Write the newest checkpoint of this session at a turn boundary, atomically.

    The end-of-session checkpoint is the only one a lost channel used to leave
    nothing of (agent_cpu fell back to a trace snapshot but had no checkpoint
    snapshot). The archive is renamed into place before its receipt, as the
    trace stream does, so a reader sees a matching pair or discards a mismatch.
    """
    workdir=Path(workdir);archive=workdir/STREAM_ARCHIVE_REL
    archive.parent.mkdir(parents=True,exist_ok=True)
    staging=archive.with_suffix(archive.suffix+'.partial')
    if staging.exists():staging.unlink()
    receipt=export_native_checkpoint(harness,session_id=session_id,destination=staging,max_bytes=max_bytes,secrets=secrets)
    os.replace(staging,archive);os.chmod(archive,0o600)
    path=workdir/STREAM_RECEIPT_REL;temporary=path.with_suffix(path.suffix+'.partial')
    with temporary.open('w',encoding='utf-8') as output:
        os.chmod(temporary,0o600);json.dump(receipt,output);output.write('\n')
    os.replace(temporary,path)
    return receipt


def checkpoint_snapshot_writer(harness,*,session_id,workdir,spec,secrets=(),clock=None):
    """A per-turn callable writing a checkpoint snapshot at most once per stream interval.

    Never raises: a snapshot is evidence beside the session. A turn that is
    still running is refused by the export itself, so a snapshot only ever
    holds whole turns.
    """
    import time
    clock=clock or time.monotonic
    written=[0.0]
    def write(turn=0):
        if spec.native_checkpoint=='disabled' or spec.stream_interval_s<=0:return False
        now=clock()
        if written[0] and now-written[0]<spec.stream_interval_s:return False
        try:
            export_native_checkpoint_snapshot(harness,session_id=session_id,workdir=workdir,
                max_bytes=spec.max_bytes,secrets=secrets)
        except Exception:
            return False
        written[0]=now
        return True
    return write
