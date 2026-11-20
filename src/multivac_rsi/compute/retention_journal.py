"""Private, ledger-anchored compute evidence; publication never dispatches work."""
import hashlib
import json
import os
from pathlib import Path
import re
from multivac_rsi.budget import LedgerKind
from multivac_rsi.config_snapshot import freeze_json,thaw_json
from multivac_rsi import legacy_identifiers


def _encoded(body):
    return json.dumps(thaw_json(freeze_json(body)),sort_keys=True,separators=(',',':'),
                      ensure_ascii=False,allow_nan=False).encode('utf-8')


class RetentionJournal:
    """Exclusive records followed by a durable Ledger marker.

    An orphan publication is unresolved, never permission to fall back to an
    older checkpoint. No commands, environment values, or credentials belong
    in payloads. This journal does not resolve an unacknowledged provision.
    """
    def __init__(self,root,ledger,authority,*,max_checkpoint_bytes=4194304):
        if type(max_checkpoint_bytes) is not int or max_checkpoint_bytes<1:
            raise ValueError('compute retention size limit must be positive')
        root=Path(root)
        if any(p.is_symlink() or getattr(p,'is_junction',lambda:False)() for p in (root,*root.parents)):
            raise ValueError('compute retention root must not be linked')
        root.mkdir(parents=True,exist_ok=True)
        self.root=root.resolve();self.ledger=ledger;self.max_bytes=max_checkpoint_bytes
        self.authority_sha256=hashlib.sha256(_encoded(authority)).hexdigest()

    def _folder(self,lid):
        if not isinstance(lid,str) or not re.fullmatch('lease-[a-f0-9]{12}',lid):
            raise ValueError('compute retention lease identity differs')
        folder=self.root/lid
        if folder.is_symlink() or getattr(folder,'is_junction',lambda:False)():
            raise ValueError('compute retention directory must not be linked')
        return folder

    def _markers(self,lid):
        return [entry for entry in self.ledger if entry.kind is LedgerKind.NOTE and entry.ref==lid
                and legacy_identifiers.current(entry.data.get('compute_retention'))=='multivac_rsi.compute_retention.v1'
                and entry.data.get('authority_sha256')==self.authority_sha256]

    def identifiers(self):
        return tuple(sorted({entry.ref for entry in self.ledger if entry.kind is LedgerKind.NOTE
            and legacy_identifiers.current(entry.data.get('compute_retention'))=='multivac_rsi.compute_retention.v1'
            and entry.data.get('authority_sha256')==self.authority_sha256}))

    def append(self,lid,stage,payload):
        if stage not in {'admission','bound','untracked'}:raise ValueError('compute retention stage differs')
        markers=self._markers(lid);sequence=len(markers)
        previous=None if not markers else markers[-1].data['sha256']
        body={'schema_version':'multivac_rsi.compute_retention.v1','lease_id':lid,'sequence':sequence,
              'authority_sha256':self.authority_sha256,'previous_sha256':previous,'stage':stage,'payload':payload}
        raw=_encoded(body)
        if len(raw)>self.max_bytes:raise ValueError('compute retention checkpoint exceeds size limit')
        folder=self._folder(lid);folder.mkdir(exist_ok=True)
        path=folder/f'{sequence:08d}.json'
        with path.open('xb') as stream:
            stream.write(raw);stream.flush();os.fsync(stream.fileno())
        sha=hashlib.sha256(raw).hexdigest()
        self.ledger.record(LedgerKind.NOTE,ref=lid,charged=False,note='compute recovery evidence',
            data={'compute_retention':'multivac_rsi.compute_retention.v1','sequence':sequence,'sha256':sha,
                  'authority_sha256':self.authority_sha256})
        return sha

    def load(self,lid):
        folder=self._folder(lid);markers=self._markers(lid)
        if not markers:raise ValueError('compute retention has no committed evidence')
        expected={f'{sequence:08d}.json' for sequence in range(len(markers))}
        if not folder.is_dir() or {path.name for path in folder.iterdir()}!=expected:
            raise ValueError('compute retention publication is missing or unresolved')
        previous=None;body=None;admission=None
        for sequence,marker in enumerate(markers):
            path=folder/f'{sequence:08d}.json'
            if path.is_symlink() or not path.is_file():raise ValueError('compute retention evidence missing or linked')
            with path.open('rb') as stream:raw=stream.read(self.max_bytes+1)
            if len(raw)>self.max_bytes:raise ValueError('compute retention checkpoint exceeds size limit')
            sha=hashlib.sha256(raw).hexdigest()
            if (set(marker.data)!={'compute_retention','sequence','sha256','authority_sha256'} or marker.charged
                or type(marker.data['sequence']) is not int or marker.data['sequence']!=sequence
                or marker.data['sha256']!=sha):raise ValueError('compute retention ledger binding differs')
            body=json.loads(raw)
            if (not isinstance(body,dict) or set(body)!={'schema_version','lease_id','sequence','authority_sha256','previous_sha256','stage','payload'}
                or legacy_identifiers.current(body['schema_version'])!='multivac_rsi.compute_retention.v1' or body['lease_id']!=lid
                or type(body['sequence']) is not int or body['sequence']!=sequence
                or body['authority_sha256']!=self.authority_sha256 or body['previous_sha256']!=previous
                or body['stage'] not in {'admission','bound','untracked'} or not isinstance(body['payload'],dict)
                or (sequence==0)!=(body['stage']=='admission')):
                raise ValueError('compute retention identity, history or authority differs')
            previous=sha
            if sequence==0:admission=body['payload']
            else:
                checkpoint=body['payload'];lease=checkpoint.get('lease')
                if (set(checkpoint)!={'lease','executions'} or not isinstance(lease,dict)
                    or lease.get('lease_id')!=lid
                    or any(lease.get(key)!=admission.get(key) for key in ('backend','task_id','run_id','spec','requester','resolved_sha256'))):
                    raise ValueError('compute retention checkpoint differs from original admission')
        return body
