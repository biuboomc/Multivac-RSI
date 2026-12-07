"""Retained startup artifacts shared by configured research operation services."""
import json
import os
from pathlib import Path
from multivac_rsi.candidate import ArtifactRef
from multivac_rsi.operation_evidence import OperationEvidence


def startup_sources(*,run_dir,kind,authority,sources,artifacts,restore=False,max_bytes=4194304,payload_factory=None):
    root=Path(run_dir)/'control'/(kind+'_startup')
    if restore:
        if not root.is_dir() or root.is_symlink():raise ValueError('retained startup binding missing or linked')
    else:root.mkdir(parents=True,exist_ok=False)
    record=OperationEvidence(kind=kind+'_startup',root=root,authority=authority,max_bytes=max_bytes)
    receipt=root/'receipt.json'
    if restore:
        if receipt.is_symlink() or not receipt.is_file():raise ValueError('startup binding receipt missing or linked')
        with receipt.open('rb') as stream:raw=stream.read(65537)
        if len(raw)>65536:raise ValueError('startup binding receipt exceeds limit')
        saved=json.loads(raw)
        if not isinstance(saved,dict) or set(saved)!={'manifest_sha256'}:raise ValueError('startup binding receipt differs')
        body=record.load('binding',expected_sha256=saved['manifest_sha256'],artifacts=artifacts)
        if set(body['inputs'])!=set(sources):raise ValueError('startup source declarations differ')
        refs={name:ArtifactRef(**value) for name,value in body['inputs'].items()}
        if any(ref.sha256!=sources[name]['sha256'] for name,ref in refs.items()):raise ValueError('retained startup source identity differs')
        return refs,body['payload'],saved['manifest_sha256']
    refs={}
    for name,source in sources.items():
        ref=artifacts.add_path(source['path'])
        if ref.sha256!=source['sha256']:raise ValueError('startup source identity differs')
        refs[name]=ref
    payload=payload_factory(refs) if payload_factory is not None else {}
    sha=record.commit('binding',record.authority_sha256,payload,refs)
    with receipt.open('x',encoding='utf-8') as stream:
        json.dump({'manifest_sha256':sha},stream);stream.flush();os.fsync(stream.fileno())
    return refs,payload,sha


def has_retained_startup(run_dir, kind):
    """Return False on a fresh fork whose ``control/<kind>_startup`` has not been bound yet."""
    root = Path(run_dir) / "control" / (kind + "_startup")
    if root.is_symlink():
        return True
    if not root.exists():
        fork_lineage = Path(run_dir) / "control" / "fork_lineage.json"
        if fork_lineage.is_file() and not fork_lineage.is_symlink():
            return False
    return True
