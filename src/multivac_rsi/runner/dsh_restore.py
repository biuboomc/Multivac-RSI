"""Validate a native checkpoint and install a resume-only SDK loader overlay.

This is a harness transport binding, not a worker/session reattachment claim.
The caller owns the frozen checkpoint identity and original runtime authority.
"""
import hashlib
import json
from pathlib import Path, PurePosixPath
import re


def native_restore_patch(profile: Path, workdir: Path, raw: dict) -> Path:
    required={'session_id','session_relative_path','session_sha256','minimum_seq'}
    if not isinstance(raw, dict) or set(raw)!=required:
        raise ValueError('native checkpoint requires exact identity fields')
    sid=raw['session_id'];relative=raw['session_relative_path'];digest=raw['session_sha256'];seq=raw['minimum_seq']
    if not isinstance(sid,str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,127}',sid):
        raise ValueError('invalid native session identity')
    if not isinstance(relative,str) or '\\' in relative:
        raise ValueError('invalid native checkpoint path')
    parts=PurePosixPath(relative)
    if parts.is_absolute() or '..' in parts.parts or not parts.parts or parts.parts[0]!='sessions' or parts.parent.name!=sid or parts.name!='session.v3.jsonl.zstd':
        raise ValueError('native checkpoint must belong to the selected session')
    if not isinstance(digest,str) or not re.fullmatch(r'[0-9a-f]{64}',digest) or type(seq) is not int or seq<1:
        raise ValueError('invalid native checkpoint digest or sequence')
    profile=Path(profile).resolve(strict=True)
    checkpoint=profile.joinpath(*parts.parts)
    cursor=profile
    for part in parts.parts:
        cursor=cursor/part
        if cursor.is_symlink():raise ValueError('native checkpoint cannot traverse symlinks')
    if not checkpoint.is_file() or hashlib.sha256(checkpoint.read_bytes()).hexdigest()!=digest:
        raise ValueError('native checkpoint content differs')
    workdir=Path(workdir).resolve(strict=True)
    receipt=workdir/'.rsi/native_resume_receipt.json'
    if receipt.exists() or receipt.is_symlink():
        raise ValueError('native resume receipt already exists; preserve previous recovery evidence')
    receipt.parent.mkdir(exist_ok=True)
    directory=profile/'runtime_patches';directory.mkdir(exist_ok=True)
    module=Path(__file__).with_name('dsh_restore_server.mjs').read_bytes()
    target=directory/('restore-server-'+hashlib.sha256(module).hexdigest()[:16]+'.mjs')
    _write_once(target,module)
    patch=[{'id':'sdk-jsonrpc-server','disabled':True},
           {'insert':[{'id':'multivac-rsi-dsh-native-restore','name':str(target),
                       'config':{'sessionId':sid,'minimumSeq':seq,'cwd':str(workdir),'receiptPath':str(receipt)}}]}]
    data=(json.dumps(patch,sort_keys=True)+'\n').encode()
    path=directory/('native-restore-'+hashlib.sha256(data).hexdigest()[:16]+'.json')
    _write_once(path,data)
    return path


def _write_once(path,data):
    if path.is_symlink():raise ValueError('native restore overlay is a symlink')
    try:
        with path.open('xb') as stream:stream.write(data)
    except FileExistsError:
        if path.read_bytes()!=data:raise ValueError('native restore overlay differs')
