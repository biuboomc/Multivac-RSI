"""Private immutable operation inputs; recovery never reconstructs Agent intent."""
from collections.abc import Mapping
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import re
from rsiplat.candidate import ArtifactRef
from rsiplat.config_snapshot import freeze_json,thaw_json


def _encoded(value):
    return json.dumps(thaw_json(freeze_json(value)),sort_keys=True,separators=(',',':'),
                      ensure_ascii=False,allow_nan=False).encode('utf-8')


def _digest(value):return hashlib.sha256(_encoded(value)).hexdigest()


class OperationEvidence:
    def __init__(self,*,kind,root,authority,max_bytes=4194304):
        if not isinstance(kind,str) or not kind:raise ValueError('operation kind is required')
        if not isinstance(authority,Mapping) or not authority:raise ValueError('operation startup authority is required')
        if type(max_bytes) is not int or max_bytes<1:raise ValueError('operation manifest limit must be positive')
        self.kind=kind;self.root=Path(root).resolve(strict=True)
        self.authority_sha256=_digest(authority);self.max_bytes=max_bytes

    def _path(self,identifier):
        if not isinstance(identifier,str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,127}',identifier):
            raise ValueError('operation manifest identity is invalid')
        folder=self.root/identifier
        if folder.is_symlink() or getattr(folder,'is_junction',lambda:False)():raise ValueError('operation manifest directory is linked')
        return folder/'manifest.json'

    def commit(self,identifier,binding,payload,inputs):
        if not isinstance(binding,str) or not re.fullmatch('[a-f0-9]{64}',binding):raise ValueError('operation binding must be sha256')
        if not isinstance(payload,Mapping) or not isinstance(inputs,Mapping) or not inputs:
            raise ValueError('operation payload and input references are required')
        if any(not isinstance(name,str) or not name or not isinstance(ref,ArtifactRef) for name,ref in inputs.items()):
            raise TypeError('operation inputs must be typed artifact references')
        body={'schema_version':'rsiplat.operation_manifest.v1','kind':self.kind,'request_id':identifier,
              'binding_sha256':binding,'authority_sha256':self.authority_sha256,'payload':payload,
              'inputs':{name:asdict(ref) for name,ref in inputs.items()}}
        sha=_digest(body);encoded=_encoded({'manifest':body,'manifest_sha256':sha})
        if len(encoded)>self.max_bytes:raise ValueError('operation manifest exceeds configured size limit')
        path=self._path(identifier);path.parent.mkdir(exist_ok=True)
        # Exclusive publication precedes execution. An interrupted/abandoned
        # publication is not permission to run the request again.
        with path.open('xb') as stream:
            stream.write(encoded);stream.flush();os.fsync(stream.fileno())
        return sha

    def load(self,identifier,*,expected_sha256,artifacts):
        if not isinstance(expected_sha256,str) or not re.fullmatch('[a-f0-9]{64}',expected_sha256):
            raise ValueError('operation manifest expected identity is required')
        path=self._path(identifier)
        if path.is_symlink() or not path.is_file():raise ValueError('operation manifest missing or linked')
        with path.open('rb') as stream:raw=stream.read(self.max_bytes+1)
        if len(raw)>self.max_bytes:raise ValueError('operation manifest exceeds configured size limit')
        envelope=json.loads(raw)
        if not isinstance(envelope,dict) or set(envelope)!={'manifest','manifest_sha256'}:
            raise ValueError('operation manifest envelope differs')
        body=envelope['manifest']
        required={'schema_version','kind','request_id','binding_sha256','authority_sha256','payload','inputs'}
        if (not isinstance(body,dict) or set(body)!=required or body['schema_version']!='rsiplat.operation_manifest.v1'
            or body['kind']!=self.kind or body['request_id']!=identifier or body['authority_sha256']!=self.authority_sha256
            or envelope['manifest_sha256']!=expected_sha256 or _digest(body)!=expected_sha256
            or not isinstance(body['payload'],dict) or not isinstance(body['binding_sha256'],str)
            or not re.fullmatch('[a-f0-9]{64}',body['binding_sha256'])):
            raise ValueError('operation manifest identity or authority differs')
        if not isinstance(body['inputs'],dict) or not body['inputs']:raise ValueError('operation manifest inputs are missing')
        for raw_ref in body['inputs'].values():
            ref=ArtifactRef(**raw_ref)
            if (not isinstance(ref.sha256,str) or not re.fullmatch('[a-f0-9]{64}',ref.sha256)
                or type(ref.size_bytes) is not int or ref.size_bytes<0 or type(ref.is_dir) is not bool):
                raise ValueError('retained input reference differs')
            path=artifacts.resolve(ref)
            if path.is_dir()!=ref.is_dir:raise ValueError('retained input type differs')
        return thaw_json(freeze_json(body))
