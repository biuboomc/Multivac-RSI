"""Backend-private durable command admission; uncertainty never redispatches.

This is a reusable worker/backend building block, not resource attachment or
an execution-status implementation. Credentials/argv/env stay in dispatch memory.
"""
import hashlib
import json
import os
from pathlib import Path
import re
import uuid
from multivac_rsi.compute.backend import BackendObservationError
from multivac_rsi.compute.execution import ExecutionRequest,ExecutionHandle
from multivac_rsi import legacy_identifiers


class DurableExecutionAdmission:
    def __init__(self,root,*,authority_sha256):
        self.root=Path(root)
        if self.root.is_symlink() or not self.root.is_dir():raise ValueError('execution admission root must be an existing private directory')
        self.root=self.root.resolve(strict=True)
        if not isinstance(authority_sha256,str) or not re.fullmatch('[a-f0-9]{64}',authority_sha256):
            raise ValueError('execution admission authority must be sha256')
        self.authority_sha256=authority_sha256

    def _identity(self,resource,request_id):
        if not isinstance(resource,str) or not resource or len(resource)>4096 or '\0' in resource:
            raise ValueError('original execution resource identity is required')
        if not isinstance(request_id,str) or not re.fullmatch('[A-Za-z0-9][A-Za-z0-9_.-]{0,127}',request_id):
            raise ValueError('execution admission request identity differs')
        digest=hashlib.sha256(resource.encode('utf-8')).hexdigest()
        folder=self.root/digest
        if folder.is_symlink():raise ValueError('execution admission resource directory is linked')
        return folder/(request_id+'.json'),digest

    def handle_id(self,resource,request_id):
        return 'command-'+self._identity(resource,request_id)[1]+'-'+request_id

    @staticmethod
    def _encoded(body):
        return json.dumps(body,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode('utf-8')

    def lookup(self,resource,request_id):
        path,digest=self._identity(resource,request_id)
        if not path.exists() and not path.is_symlink():return None
        if path.is_symlink() or not path.is_file():raise BackendObservationError('original command admission missing or linked; do not redispatch')
        with path.open('rb') as stream:raw=stream.read(65537)
        if len(raw)>65536:raise BackendObservationError('command admission exceeds size limit')
        try:
            document=json.loads(raw);body=document['admission']
            if (set(document)!={'admission','sha256'} or set(body)!={'schema_version','resource_sha256',
                'request_id','request_sha256','authority_sha256','handle_id'}
                or document['sha256']!=hashlib.sha256(self._encoded(body)).hexdigest()
                or legacy_identifiers.current(body['schema_version'])!='multivac_rsi.execution_admission.v1' or body['resource_sha256']!=digest
                or body['request_id']!=request_id or body['authority_sha256']!=self.authority_sha256
                or body['handle_id']!='command-'+digest+'-'+request_id):
                raise ValueError('identity differs')
            return ExecutionHandle(body['handle_id'],body['request_sha256'])
        except (ValueError,TypeError,KeyError) as error:
            raise BackendObservationError('original command admission cannot be verified; do not redispatch') from error

    def begin(self,resource,request,dispatch):
        if not isinstance(request,ExecutionRequest) or not callable(dispatch):raise TypeError('typed request and trusted dispatcher required')
        path,digest=self._identity(resource,request.request_id)
        existing=self.lookup(resource,request.request_id)
        if existing is not None:
            if existing.request_sha256!=request.sha256:raise ValueError('original command identity binds a different request')
            return existing
        path.parent.mkdir(mode=0o700,exist_ok=True)
        handle=ExecutionHandle('command-'+digest+'-'+request.request_id,request.sha256)
        body={'schema_version':'multivac_rsi.execution_admission.v1','resource_sha256':digest,
            'request_id':request.request_id,'request_sha256':request.sha256,
            'authority_sha256':self.authority_sha256,'handle_id':handle.id}
        document={'admission':body,'sha256':hashlib.sha256(self._encoded(body)).hexdigest()}
        temporary=path.with_name('.admission-'+uuid.uuid4().hex)
        with temporary.open('xb') as stream:
            os.chmod(temporary,0o600)
            stream.write(self._encoded(document));stream.flush();os.fsync(stream.fileno())
        try:
            os.link(temporary,path)  # exclusive publication elects one dispatcher
        except FileExistsError:
            existing=self.lookup(resource,request.request_id)
            if existing is None or existing.request_sha256!=request.sha256:
                raise BackendObservationError('concurrent command admission unresolved; do not redispatch')
            return existing
        finally:temporary.unlink()
        directory=os.open(path.parent,os.O_RDONLY)
        try:os.fsync(directory)
        finally:os.close(directory)
        # A crash before/inside dispatch deliberately remains admitted/unknown.
        # A new controller must observe this identity; it cannot call dispatch again.
        dispatch(resource,request,handle)
        return handle
