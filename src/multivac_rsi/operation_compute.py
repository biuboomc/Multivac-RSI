"""Immutable operation-to-lease links, published before compute side effects."""
from dataclasses import dataclass,asdict
import hashlib,json,os,re,threading
from multivac_rsi.config_snapshot import freeze_json,thaw_json
from multivac_rsi.budget import LedgerKind
from multivac_rsi import legacy_identifiers


def encoded(value):
    return json.dumps(thaw_json(freeze_json(value)),sort_keys=True,separators=(',',':'),
                      ensure_ascii=False,allow_nan=False).encode('utf-8')


@dataclass(frozen=True)
class ComputeEvidenceLink:
    kind: str
    job_id: str
    manifest_sha256: str
    authority_sha256: str
    phase: str
    lease_id: str
    request_id: str | None
    sha256: str

    def __post_init__(self):
        if not isinstance(self.kind,str) or not self.kind:raise ValueError('compute binding kind is required')
        if not isinstance(self.job_id,str) or not re.fullmatch('[A-Za-z0-9][A-Za-z0-9_.-]{0,127}',self.job_id):
            raise ValueError('compute binding job identity differs')
        if any(not isinstance(sha,str) or not re.fullmatch('[a-f0-9]{64}',sha)
               for sha in (self.manifest_sha256,self.authority_sha256,self.sha256)):
            raise ValueError('compute binding digest differs')
        if not isinstance(self.lease_id,str) or not re.fullmatch('lease-[a-f0-9]{12}',self.lease_id):
            raise ValueError('compute binding lease differs')
        if self.phase not in {'lease_request','execution_request'}:raise ValueError('compute binding phase differs')
        if self.phase=='lease_request':
            if self.request_id is not None:raise ValueError('lease binding cannot name a command')
        elif not isinstance(self.request_id,str) or not re.fullmatch('[A-Za-z0-9][A-Za-z0-9_.-]{0,127}',self.request_id):
            raise ValueError('compute binding command differs')

    def to_dict(self):return asdict(self)


class OperationComputeBindings:
    def __init__(self,evidence,identifier,manifest_sha256,journal=None):
        self.evidence,self.identifier,self.manifest_sha256=evidence,identifier,manifest_sha256
        self.root=evidence.control_directory_for(identifier)/'compute'
        self.journal=journal;self._links=[];self._lock=threading.RLock()

    def _path(self,link):
        folder=self.root/link.lease_id
        if link.phase=='execution_request':folder=folder/'executions'
        for path in (self.root,folder.parent,folder):
            if path.is_symlink() or getattr(path,'is_junction',lambda:False)():raise ValueError('compute binding directory is linked')
        return folder/('lease.json' if link.phase=='lease_request' else link.request_id+'.json')

    def _commit(self,phase,payload):
        with self._lock:
            owner={'kind':self.evidence.kind,'job_id':self.identifier,'manifest_sha256':self.manifest_sha256,
                   'authority_sha256':self.evidence.authority_sha256,'phase':phase,
                   'lease_id':payload['lease_id'],'request_id':payload.get('request_id')}
            resource=None
            if phase=='execution_request':
                resource=next((link.sha256 for link in self._links if link.lease_id==payload['lease_id'] and link.phase=='lease_request'),None)
                if resource is None:raise ValueError('execution lacks its original operation lease binding')
            body={'schema_version':'multivac_rsi.operation_compute.v1',**owner,'resource_binding_sha256':resource,'payload':payload}
            sha=hashlib.sha256(encoded(body)).hexdigest();link=ComputeEvidenceLink(**owner,sha256=sha)
            raw=encoded({'binding':body,'sha256':sha})
            if len(raw)>self.evidence.max_bytes:raise ValueError('operation compute binding exceeds size limit')
            path=self._path(link);path.parent.mkdir(parents=True,exist_ok=True)
            with path.open('xb') as stream:
                stream.write(raw);stream.flush();os.fsync(stream.fileno())
            self._links.append(link)
            if self.journal is not None:self.journal.append(self.evidence.kind+'_compute_requested',
                job_id=self.identifier,lease_id=link.lease_id,phase=phase,request_id=link.request_id,
                compute_binding_sha256=sha,manifest_sha256=self.manifest_sha256,research_owner='agent')
            return link

    def lease_requested(self,payload):return self._commit('lease_request',payload)
    def execution_requested(self,payload):return self._commit('execution_request',payload)
    def project(self):
        with self._lock:return [link.to_dict() for link in self._links]

    def discover(self,ledger):
        """Find original identities from the authoritative scoped ledger index."""
        owner={'kind':self.evidence.kind,'job_id':self.identifier,'manifest_sha256':self.manifest_sha256,
               'authority_sha256':self.evidence.authority_sha256}
        refs=[entry.data['operation_compute'] for entry in ledger if entry.kind is LedgerKind.NOTE
            and isinstance(entry.data.get('operation_compute'),dict)
            and all(entry.data['operation_compute'].get(key)==value for key,value in owner.items())]
        return refs,self.load(refs,ledger)

    def restore_links(self,ledger):
        refs,_=self.discover(ledger)
        with self._lock:
            if self._links:raise ValueError('operation links are already loaded')
            self._links=[ComputeEvidenceLink(**ref) for ref in refs]

    def load(self,refs,ledger):
        self.evidence.validate_binding(self.identifier,expected_sha256=self.manifest_sha256)
        if not isinstance(refs,list):raise ValueError('operation compute links must be a list')
        links=[ComputeEvidenceLink(**ref) for ref in refs];records=[];seen=set();resources={};paths=set()
        for link in links:
            key=(link.phase,link.lease_id,link.request_id)
            if key in seen:raise ValueError('operation compute link is duplicated')
            seen.add(key)
            if (link.kind!=self.evidence.kind or link.job_id!=self.identifier
                or link.manifest_sha256!=self.manifest_sha256 or link.authority_sha256!=self.evidence.authority_sha256):
                raise ValueError('operation compute owner differs')
            path=self._path(link);paths.add(path)
            if path.is_symlink() or not path.is_file():raise ValueError('operation compute evidence missing or linked')
            with path.open('rb') as stream:raw=stream.read(self.evidence.max_bytes+1)
            if len(raw)>self.evidence.max_bytes:raise ValueError('operation compute binding exceeds size limit')
            envelope=json.loads(raw);body=envelope.get('binding') if isinstance(envelope,dict) else None
            owner=link.to_dict();owner.pop('sha256')
            if (not isinstance(envelope,dict) or set(envelope)!={'binding','sha256'} or envelope['sha256']!=link.sha256 or not isinstance(body,dict)
                or set(body)!={'schema_version',*owner,'resource_binding_sha256','payload'}
                or legacy_identifiers.current(body['schema_version'])!='multivac_rsi.operation_compute.v1'
                or any(body[key]!=value for key,value in owner.items()) or hashlib.sha256(encoded(body)).hexdigest()!=link.sha256):
                raise ValueError('operation compute identity or digest differs')
            payload=body['payload']
            if not isinstance(payload,dict) or payload.get('lease_id')!=link.lease_id:raise ValueError('operation compute payload differs')
            if link.phase=='lease_request':
                if (set(payload)!={'lease_id','role','spec','requester','resolved_sha256'} or body['resource_binding_sha256'] is not None
                    or not isinstance(payload['spec'],dict) or payload['role']!=payload['spec'].get('role')
                    or payload['requester'] not in {'agent','host'} or not isinstance(payload['resolved_sha256'],str)
                    or not re.fullmatch('[a-f0-9]{64}',payload['resolved_sha256'])):raise ValueError('operation lease request differs')
                resources[link.lease_id]=link.sha256
            elif (set(payload)!={'lease_id','request_id','semantic_sha256','request_sha256'} or payload['request_id']!=link.request_id
                  or body['resource_binding_sha256']!=resources.get(link.lease_id) or link.lease_id not in resources
                  or any(not isinstance(payload[key],str) or not re.fullmatch('[a-f0-9]{64}',payload[key])
                         for key in ('semantic_sha256','request_sha256'))):
                raise ValueError('operation execution resource binding differs')
            matches=[entry for entry in ledger if entry.kind is LedgerKind.NOTE and entry.ref==link.lease_id
                     and entry.data.get('operation_compute')==link.to_dict()]
            if len(matches)!=1 or matches[0].charged:raise ValueError('operation compute lacks unique ledger evidence')
            records.append(body)
        if self.root.exists():
            actual=set()
            for path in self.root.rglob('*'):
                if path.is_symlink() or getattr(path,'is_junction',lambda:False)():raise ValueError('operation compute directory contains links')
                if path.is_file():actual.add(path)
            if actual!=paths:raise ValueError('operation compute publication is missing or unresolved')
        anchored=[entry.data['operation_compute'] for entry in ledger if entry.kind is LedgerKind.NOTE
            and isinstance(entry.data.get('operation_compute'),dict)
            and all(entry.data['operation_compute'].get(key)==value for key,value in
                {'kind':self.evidence.kind,'job_id':self.identifier,'manifest_sha256':self.manifest_sha256,
                 'authority_sha256':self.evidence.authority_sha256}.items())]
        if anchored!=[link.to_dict() for link in links]:raise ValueError('operation compute ledger inventory differs')
        return records
